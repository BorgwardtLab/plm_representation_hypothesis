"""Mutual k-NN under three candidate sets, and ortholog precision / recall at k.

Ports the Part 2 masking cells and the Part 3 precision@k cell of
comparing_PLM_spaces_clean.ipynb, on the same rows (homolog-survivor mask) and masks.
"""
import itertools

import numpy as np
import pandas as pd

from .data import FAMILY5, KS, SPACES, pair_cat

K_HOM = max(KS)
KMAX_ON = 10


def strip_homologs(ix, H_dir, kmax=K_HOM):
    """Drop every homolog (directed MMseqs2 hit of the query) from a top-50 list, left-pack,
    keep the best kmax; also the number of survivors per row."""
    out = np.full((ix.shape[0], kmax), -1, np.int32)
    surv = np.zeros(ix.shape[0], np.int16)
    ip, ind = H_dir.indptr, H_dir.indices
    for i in range(ix.shape[0]):
        row = ind[ip[i]:ip[i + 1]]
        c = ix[i][ix[i] >= 0]
        c = c[~np.isin(c, row, assume_unique=False)]
        surv[i] = len(c)
        out[i, :min(len(c), kmax)] = c[:kmax]
    return out, surv


def neigh_no_ortho(ix_all, gcode, has_gn, kmax=max(KS)):
    """Top-kmax neighbours with same-gene neighbours removed (pool-wide, every row)."""
    ix = ix_all
    bad = ix < 0
    safe = np.where(bad, 0, ix)
    orth = (gcode[safe] == gcode[:, None]) & has_gn[:, None] & ~bad
    bad |= orth
    out = np.take_along_axis(ix, np.argsort(bad, axis=1, kind="stable"), axis=1)[:, :kmax]
    assert (out >= 0).all(), "fewer than kmax neighbours left after masking"
    return out


def mk_masked(ia, ib, k, m):
    return float(((ia[m][:, :k, None] == ib[m][:, None, :k]).any(2).sum(1) / k).mean())


def mutual_knn_cond3(idx, pool, spaces=SPACES):
    """{'pair': {cond: DataFrame k x 'a|b'}, 'cat': {cond: DataFrame k x category},
    'family': {cond: DataFrame k x ['within', 'cross']}, 'coverage': [frac usable at k]}."""
    pairs = list(itertools.combinations(spaces, 2))
    idx_nohom, surv = {}, {}
    for sp in spaces:
        idx_nohom[sp], surv[sp] = strip_homologs(idx[sp], pool.H_dir)
    surv_min = np.min(np.stack([surv[sp] for sp in spaces]), axis=0)
    cov = [float((surv_min >= k).mean()) for k in KS]
    cond3 = {"all proteins": {sp: idx[sp][:, :max(KS)] for sp in spaces},
             "orthologs masked": {sp: neigh_no_ortho(idx[sp], pool.gcode, pool.has_gn)
                                  for sp in spaces},
             "all homologs masked": idx_nohom}
    cats = {}
    for a, b in pairs:
        cats.setdefault(pair_cat(a, b), []).append(f"{a}|{b}")
    out = {"pair": {}, "cat": {}, "family": {}, "coverage": cov}
    for cn, L in cond3.items():
        pp = pd.DataFrame({f"{a}|{b}": [mk_masked(L[a], L[b], k, surv_min >= k) for k in KS]
                           for a, b in pairs}, index=KS)
        pp.index.name = "k"
        out["pair"][cn] = pp
        out["cat"][cn] = pd.DataFrame({c: pp[keys].mean(axis=1).values for c, keys in cats.items()},
                                      index=KS)
        within = [f"{a}|{b}" for a, b in pairs if FAMILY5[a] == FAMILY5[b]]
        cross = [f"{a}|{b}" for a, b in pairs if FAMILY5[a] != FAMILY5[b]]
        out["family"][cn] = pd.DataFrame({"within": pp[within].mean(axis=1).values,
                                          "cross": pp[cross].mean(axis=1).values}, index=KS)
        print(f"    mutual k-NN [{cn}] done", flush=True)
    return out


def precision_recall(idx, pool, spaces=SPACES):
    ks = np.arange(1, KMAX_ON + 1)
    gene = pool.gene
    prec, rec = {}, {}
    for sp in spaces:
        cum = np.cumsum(gene[idx[sp][:, :KMAX_ON]] == gene[:, None], axis=1)
        prec[sp] = (cum[pool.full_c] / ks).mean(0)
        rec[sp] = (cum[pool.has_o] / pool.n_orth[pool.has_o, None]).mean(0)
    return prec, rec
