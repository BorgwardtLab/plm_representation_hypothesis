"""Linear CKA over the pool, the five-family exhaustive permutation test, and the Mantel
correlation between CKA (global) and masked mutual k-NN at k = 10 (local)."""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sympy.utilities.iterables import multiset_permutations

from .data import FAMILY5, ORDER, SPACES


def _fro2(A, B):
    return float(((B.T @ A).astype(np.float64) ** 2).sum())


def cka_matrix(emb, spaces=SPACES):
    """Feature-space linear CKA on centred features, as the Part 1 cell (float32 products)."""
    X = {sp: np.asarray(emb[sp], dtype=np.float32) for sp in spaces}
    for sp in spaces:                                   # whitened matrices are centred on the
        X[sp] = X[sp] - X[sp].mean(0, keepdims=True)    # fit rows only; re-centre on the pool
    self_ = {sp: _fro2(X[sp], X[sp]) for sp in spaces}
    M = pd.DataFrame(np.eye(len(spaces)), index=spaces, columns=spaces)
    for a, b in itertools.combinations(spaces, 2):
        M.loc[a, b] = M.loc[b, a] = _fro2(X[a], X[b]) / np.sqrt(self_[a] * self_[b])
        print(f"    CKA {a} | {b}: {M.loc[a, b]:.3f}", flush=True)
    return M.loc[ORDER, ORDER]


def family_permutation_test(C, spaces=ORDER, stat=np.mean):
    """Within - cross family gap of `stat`, exact p over every relabelling of the families."""
    M = np.array([[float(C.loc[a, b]) for b in spaces] for a in spaces])
    iu = np.triu_indices(len(spaces), 1)
    v = M[iu]
    labs = [FAMILY5[m] for m in spaces]

    def gap(l):
        same = np.array([l[i] == l[j] for i, j in zip(*iu)])
        return stat(v[same]) - stat(v[~same]), stat(v[same]), stat(v[~same]), int(same.sum())
    obs, w, c, n_w = gap(labs)
    null = np.array([gap(list(p))[0] for p in multiset_permutations(labs)])
    return {"within": w, "cross": c, "gap": obs, "n_within_pairs": n_w,
            "n_cross_pairs": len(v) - n_w, "p_exact": float(np.mean(null >= obs - 1e-12)),
            "n_relabelings": len(null), "null_max_gap": float(null.max())}


def mantel(C, mknn_pair_masked, k=10, spaces=ORDER, B=9999, seed=0):
    """Spearman rho between CKA and masked mutual k-NN at k over the 55 pairs, with a label
    permutation null over the 11 models (as the Figure 2 panel e cell)."""
    pos = {m: i for i, m in enumerate(spaces)}
    n = len(spaces)
    X = np.full((n, n), np.nan)
    Y = np.full((n, n), np.nan)
    for a, b in itertools.combinations(spaces, 2):
        key = f"{a}|{b}" if f"{a}|{b}" in mknn_pair_masked.columns else f"{b}|{a}"
        i, j = pos[a], pos[b]
        X[i, j] = X[j, i] = float(C.loc[a, b])
        Y[i, j] = Y[j, i] = float(mknn_pair_masked.loc[k, key])
    iu = np.triu_indices(n, 1)
    x, y = X[iu], Y[iu]
    cross = np.array([FAMILY5[spaces[i]] != FAMILY5[spaces[j]] for i, j in zip(*iu)])
    out = {}
    for lab, cells in (("all", np.ones(len(x), bool)), ("cross", cross)):
        rng = np.random.default_rng(seed)
        obs = float(spearmanr(x[cells], y[cells]).statistic)
        ge = 0
        for _ in range(B):
            pi = rng.permutation(n)
            yp = Y[np.ix_(pi, pi)][iu][cells]
            if abs(float(spearmanr(x[cells], yp).statistic)) >= abs(obs) - 1e-12:
                ge += 1
        out[lab] = {"rho": obs, "p": (1 + ge) / (1 + B), "n": int(cells.sum())}
    return out
