"""Pfam annotation transfer (top-1 neighbour), confidence AUROCs and the PLM ensemble.

Ports the annotation-transfer cell and the label-vote (set version, rule used) cell of
representational_disagreement.ipynb: same masks, same k, same scoring, no logit / CV parts.
"""
import itertools
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import CONDS, K_T, LOW_HOM, SPACES


def filtered_knn(cand, cond, pool, k=K_T):
    """First k neighbours of every protein in rank order after masking; -1 = none left."""
    n = pool.n
    bad = (cand == np.arange(n)[:, None]) | (cand < 0)
    if cond != "all candidates":
        bad |= (pool.gid[cand] == pool.gid[:, None]) & (pool.gid[:, None] >= 0)
    if cond == "homologs masked":
        hit = pool.Hs[np.repeat(np.arange(n), cand.shape[1]), cand.ravel()]
        bad |= np.asarray(hit).reshape(cand.shape) > 0
    order = np.argsort(bad, axis=1, kind="stable")
    keep = np.take_along_axis(cand, order[:, :k], axis=1).copy()
    keep[np.arange(k)[None, :] >= (~bad).sum(1)[:, None]] = -1
    return keep


def shared_count(A, B):
    eq = (A[:, :, None] == B[:, None, :]) & (A[:, :, None] >= 0)
    return eq.any(2).sum(1)


def neighbour_distances(E, nb, metric, chunk=4096):
    n = nb.shape[0]
    D = np.full(nb.shape, np.nan, np.float32)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(i0 + chunk, n))
        nbs_ = nb[sl]
        ok = nbs_ >= 0
        flat = np.where(ok, nbs_, 0).ravel()
        order = np.argsort(flat, kind="stable")
        V = np.empty((flat.size, E.shape[1]), np.float32)
        V[order] = np.asarray(E[flat[order]], dtype=np.float32)
        V = V.reshape(nbs_.shape[0], nbs_.shape[1], -1)
        Q = np.asarray(E[sl], dtype=np.float32)[:, None, :]
        if metric == "cosine":
            V /= np.linalg.norm(V, axis=-1, keepdims=True).clip(1e-12)
            Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True).clip(1e-12)
            d = 1.0 - (V * Q).sum(-1)
        else:
            d = np.sqrt(((V - Q) ** 2).sum(-1))
        D[sl] = np.where(ok, d, np.nan)
    return D


def transfer_top1(nb, pool):
    """Top-1 correctness per query (NaN = no annotated neighbour) and the position in nb of
    the source neighbour (-1 = none). Same rule as transfer_scores (any shared family)."""
    n = pool.n
    top1 = np.full(n, np.nan)
    src = np.full(n, -1, np.int16)
    ann = (nb >= 0) & pool.annotated[np.where(nb >= 0, nb, 0)]
    has = ann.any(1)
    first = np.where(has, ann.argmax(1), -1)
    labels = pool.labels
    for q in pool.queries:
        if first[q] < 0:
            continue
        src[q] = first[q]
        top1[q] = float(bool(labels[nb[q, first[q]]] & labels[q]))
    return top1, src


def auroc(score, y):
    ok = np.isfinite(score) & np.isfinite(y)
    yy = y[ok]
    return roc_auc_score(yy, score[ok]) if 0 < yy.mean() < 1 else np.nan


def _prf(T, Qs):
    n = len(Qs)
    P, Rc, F, H = (np.full(n, np.nan) for _ in range(4))
    for k, (t, q) in enumerate(zip(T, Qs)):
        if t is None:
            Rc[k] = F[k] = 0.0
            continue
        h = len(t & q)
        P[k], Rc[k], H[k] = h / len(t), h / len(q), float(h > 0)
        F[k] = 2 * P[k] * Rc[k] / (P[k] + Rc[k]) if h else 0.0
    return P, Rc, F, H


def _summ(P, Rc, F, H):
    ok = np.isfinite(P)
    return {"coverage_%": 100 * ok.mean(), "accuracy_%": 100 * np.nanmean(H),
            "precision_%": 100 * np.nanmean(P), "recall_%": 100 * np.mean(Rc),
            "F1_%": 100 * np.mean(F)}


def run(idx, pool, emb, metric, spaces=SPACES):
    """idx: {space: top-50 lists}; emb: {space: matrix} for the own-distance signals.
    Returns (summary, ensemble) DataFrames and the per-(cond, space) consensus/correct."""
    queries, labels = pool.queries, pool.labels
    low_hom, logdeg = pool.low_hom, pool.logdeg
    k_cand = min(idx[s].shape[1] for s in spaces)
    rows, ens_rows, per_q, sources = [], [], {}, {}
    for cond in CONDS:
        nbs = {s: filtered_knn(np.asarray(idx[s][:, :k_cand]), cond, pool) for s in spaces}
        S = {}
        for a, b in itertools.combinations(spaces, 2):
            S[(a, b)] = S[(b, a)] = shared_count(nbs[a], nbs[b])
        for a in spaces:
            cons = np.mean([S[(a, b)] for b in spaces if b != a], axis=0) / K_T
            top1, src = transfer_top1(nbs[a], pool)
            has = src >= 0
            src_idx = np.full(pool.n, -1, np.int64)
            src_idx[has] = nbs[a][np.flatnonzero(has), src[has]]
            sources[(cond, a)] = src_idx
            D = neighbour_distances(emb[a], nbs[a], metric)
            d_src = np.full(pool.n, np.nan)
            d_src[has] = D[np.flatnonzero(has), src[has]]
            d_far = np.nanmax(np.where(np.isfinite(D), D, -np.inf), axis=1)
            closeness = -d_src
            rel_closeness = -(d_src / np.where(d_far > 0, d_far, np.nan))
            cov = np.isfinite(top1)
            row = {"condition": cond, "space": a,
                   "coverage_%": 100 * cov[queries].mean(),
                   "acc_top1_%": 100 * np.nanmean(top1[queries]),
                   "AUROC_consensus": auroc(cons, top1),
                   "AUROC_homolog_degree": auroc(logdeg, top1),
                   f"AUROC_consensus_le{LOW_HOM}hom": auroc(np.where(low_hom, cons, np.nan), top1),
                   f"AUROC_degree_le{LOW_HOM}hom": auroc(np.where(low_hom, logdeg, np.nan), top1),
                   "AUROC_own_dist": auroc(closeness, top1),
                   "AUROC_own_reldist": auroc(rel_closeness, top1),
                   f"AUROC_own_dist_le{LOW_HOM}hom": auroc(np.where(low_hom, closeness, np.nan), top1),
                   f"AUROC_own_reldist_le{LOW_HOM}hom": auroc(np.where(low_hom, rel_closeness, np.nan), top1)}
            rows.append(row)
            per_q[(cond, a)] = (cons[queries], top1[queries])
        # -- PLM ensemble (label vote, rule used): common queries, every PLM proposes --
        S_src = np.stack([sources[(cond, a)][queries] for a in spaces])
        com = np.flatnonzero((S_src >= 0).all(0))
        Qs = [set(labels[queries[i]]) for i in com]
        ens, share = [], np.empty(len(com))
        for n_, i in enumerate(com):
            fc = Counter(f for j in S_src[:, i] for f in set(labels[j]))
            top = max(fc.values())
            ens.append({f for f, v in fc.items() if v > 0.5 * top})
            share[n_] = top / len(spaces)
        m_ens = _prf(ens, Qs)
        single = {a: _prf([set(labels[j]) for j in S_src[k, com]], Qs)
                  for k, a in enumerate(spaces)}
        f1_single = {a: 100 * np.mean(single[a][2]) for a in spaces}
        hit = m_ens[3]
        lo = low_hom[queries[com]]
        ens_rows.append({"condition": cond, "n_common_queries": len(com),
                         "ensemble_F1_%": 100 * np.mean(m_ens[2]),
                         "ensemble_precision_%": 100 * np.nanmean(m_ens[0]),
                         "ensemble_recall_%": 100 * np.mean(m_ens[1]),
                         "ensemble_accuracy_%": 100 * np.nanmean(hit),
                         "single_median_F1_%": float(np.median(list(f1_single.values()))),
                         "single_best_F1_%": float(max(f1_single.values())),
                         "best_single_space": max(f1_single, key=f1_single.get),
                         "AUROC_vote_share": roc_auc_score(hit, share),
                         f"AUROC_vote_share_le{LOW_HOM}hom": (roc_auc_score(hit[lo], share[lo])
                                                             if 0 < hit[lo].mean() < 1 else np.nan),
                         **{f"F1_{a}": f1_single[a] for a in spaces}})
        print(f"    transfer [{cond}] done: ensemble F1 {ens_rows[-1]['ensemble_F1_%']:.1f}, "
              f"best single {ens_rows[-1]['single_best_F1_%']:.1f}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(ens_rows), per_q
