"""ZCA whitening and the all-but-the-top control, one space at a time (float64).

zca:           mu = column mean of the fit rows, Sigma = covariance, Sigma = V diag(lam) V^T,
               lam floored at EIG_FLOOR, W = V diag(lam^-1/2) V^T, X_zca = (X - mu) W.
zca_orthofit:  same, mu / Sigma fitted on one protein per ortholog group, applied to all.
abtt:          centre on the full pool, project out the top k = max(1, d // 100) PCs.
"""
import json
import resource
import time

import numpy as np
import pandas as pd

from .data import RESULTS, SPACES, raw_matrix, matrix_path

EIG_FLOOR = 1e-8
COV_TOL = 1e-6


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9       # bytes on macOS


def spectrum_stats(lam):
    lam = np.clip(lam, 0, None)
    return {"participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()),
            "pc1_var_share": float(lam.max() / lam.sum())}


def fit_zca(Xf):
    """mu, W and the raw eigenvalues from the fit rows Xf (float64)."""
    mu = Xf.mean(0)
    Xc = Xf - mu
    Sigma = Xc.T @ Xc / (len(Xc) - 1)
    lam, V = np.linalg.eigh(Sigma)
    lam_raw = lam.copy()
    lam = np.maximum(lam, EIG_FLOOR)
    W = (V * lam ** -0.5) @ V.T
    return mu, W, lam_raw, V


def whiten_space(sp, variant, fit_rows=None):
    """Write results_zca/matrices/{variant}_{sp}.npy (float32) and return the checks row."""
    t0 = time.time()
    X = np.asarray(raw_matrix(sp), dtype=np.float64)
    n, d = X.shape
    row = {"space": sp, "variant": variant, "n": n, "d": d}
    if variant in ("zca", "zca_orthofit"):
        Xf = X if fit_rows is None else X[fit_rows]
        mu, W, lam_raw, _ = fit_zca(Xf)
        row.update(spectrum_stats(lam_raw))
        row["n_fit"] = len(Xf)
        row["min_eigenvalue"] = float(lam_raw.min())
        row["n_eig_floored"] = int((lam_raw < EIG_FLOOR).sum())
        Z = (X - mu) @ W
        Zf = Z if fit_rows is None else Z[fit_rows]
        C = Zf.T @ Zf / (len(Zf) - 1)
        row["max_abs_cov_dev"] = float(np.abs(C - np.eye(d)).max())
        row["cov_is_identity_1e-6"] = bool(row["max_abs_cov_dev"] <= COV_TOL)
        del C, Zf
    elif variant == "abtt":
        mu = X.mean(0)
        Xc = X - mu
        Sigma = Xc.T @ Xc / (n - 1)
        lam, V = np.linalg.eigh(Sigma)
        row.update(spectrum_stats(lam))
        k = max(1, d // 100)
        Vk = V[:, -k:]
        Z = Xc - (Xc @ Vk) @ Vk.T
        row["n_pcs_removed"] = k
        row["var_removed_share"] = float(lam[-k:].sum() / lam.sum())
    else:
        raise ValueError(variant)
    out = matrix_path(variant, sp)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, Z.astype(np.float32))
    row["seconds"] = round(time.time() - t0, 1)
    row["peak_rss_gb"] = round(peak_rss_gb(), 2)
    return row


def run(variants, pool, spaces=SPACES):
    rows = []
    fit_rows = pool.ortho_fit_rows()
    for variant in variants:
        for sp in spaces:
            if matrix_path(variant, sp).exists():
                continue
            r = whiten_space(sp, variant, fit_rows if variant == "zca_orthofit" else None)
            rows.append(r)
            print(f"  {variant:12s} {sp:12s} PR={r.get('participation_ratio', float('nan')):6.1f} "
                  f"PC1={r.get('pc1_var_share', float('nan')):.3f} "
                  f"cov_dev={r.get('max_abs_cov_dev', float('nan')):.1e} "
                  f"[{r['seconds']}s, peak {r['peak_rss_gb']} GB]", flush=True)
    if rows:
        path = RESULTS / "whitening_checks.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)
    return rows
