"""Whitening check in the eigenbasis: the covariance of X_zca on the fit rows is the identity
except along the eigenvalue-floored directions, which cannot reach unit variance. Reports,
per space and variant, the deviation over the floored and the non-floored directions."""
import numpy as np
import pandas as pd

from .data import RESULTS, SPACES, Pool, load_matrix, raw_matrix
from .whiten import EIG_FLOOR


def main():
    pool = Pool()
    fit = {"zca": None, "zca_orthofit": pool.ortho_fit_rows()}
    rows = []
    for variant, rows_fit in fit.items():
        for sp in SPACES:
            X = np.asarray(raw_matrix(sp), dtype=np.float64)
            Xf = X if rows_fit is None else X[rows_fit]
            Xf = Xf - Xf.mean(0)
            lam, V = np.linalg.eigh(Xf.T @ Xf / (len(Xf) - 1))
            floored = lam < EIG_FLOOR
            Z = np.asarray(load_matrix(variant, sp), dtype=np.float64)
            Zf = Z if rows_fit is None else Z[rows_fit]
            C = Zf.T @ Zf / (len(Zf) - 1)
            Cv = V.T @ C @ V                               # covariance in the eigenbasis
            dev = Cv - np.eye(len(lam))
            keep = ~floored
            rows.append({"variant": variant, "space": sp, "d": len(lam),
                         "n_eig_floored": int(floored.sum()),
                         "max_abs_dev_nonfloored": float(np.abs(dev[np.ix_(keep, keep)]).max()),
                         "max_abs_dev_floored": float(np.abs(dev[floored][:, floored]).max()) if floored.any() else 0.0,
                         "max_abs_dev_original_basis": float(np.abs(C - np.eye(len(lam))).max())})
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "whitening_checks_eigenbasis.csv", index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
