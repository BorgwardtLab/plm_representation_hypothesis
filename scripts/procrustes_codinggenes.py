"""Procrustes score between the eleven PLM spaces on the coding-gene pool (one longest isoform
per gene, 100,128 reps), from the centred pool matrices cached by comparing_PLM_spaces_clean.ipynb
under .cache/pool_matrices/.

Score (Platonic-representation style):  1 - ||A - B Q*||_F^2 / (||A||_F^2 + ||B||_F^2), A and B
column-centred, Q* the orthogonal matrix minimising ||A - B Q||_F. The residual has the closed form
||A||^2 + ||B||^2 - 2 * sum(singular values of B^T A), so one N x d_B x d_A matmul and a small SVD
per pair; unequal widths are handled implicitly (zero-padding the narrower space changes nothing).

Two variants are written:
  "normalised" (the heatmap): A and B first scaled to unit Frobenius norm, so the score is
                invariant to the overall scale of each space (rotation + scaling, as in the text).
  "raw":        centred matrices as cached, so scale differences between spaces count as error.

Writes paper/data/procrustes_codinggenes.pkl {"normalised": DataFrame, "raw": DataFrame,
"n_pool": int} and paper/data/procrustes_codinggenes.csv (the normalised matrix).
"""
import itertools
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

MAT = Path(".cache/pool_matrices")
OUT = Path("paper/data")
SPACES = ["ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2", "ESM2-3B", "ESMC-300M", "ESMC-600M",
          "ProtT5", "ProstT5", "SaProt", "ProstT5-3Di"]

accs = np.load(MAT / "codinggenes_accs.npy", allow_pickle=False)
X, fro2 = {}, {}
for sp in SPACES:
    X[sp] = np.array(np.load(MAT / f"codinggenes_{sp}.npy", mmap_mode="r"), dtype=np.float32)
    assert X[sp].shape[0] == len(accs), sp
    X[sp] -= X[sp].mean(0, keepdims=True)                     # cached centred; harmless re-centre
    fro2[sp] = float((X[sp].astype(np.float64) ** 2).sum())
print(f"pool: {len(accs):,} reps, {len(SPACES)} spaces", flush=True)

def nuclear(a, b):
    """sum of singular values of X[b]^T X[a]  (= trace(B^T A Q*) at the optimal rotation)."""
    M = (X[b].T @ X[a]).astype(np.float64)
    return float(np.linalg.svd(M, compute_uv=False).sum())

raw = pd.DataFrame(np.eye(len(SPACES)), index=SPACES, columns=SPACES, dtype=float)
nrm = raw.copy()
t0 = time.time()
for a, b in itertools.combinations(SPACES, 2):
    s = nuclear(a, b)
    # raw scale: residual = |A|^2 + |B|^2 - 2 s
    raw.loc[a, b] = raw.loc[b, a] = 1.0 - (fro2[a] + fro2[b] - 2 * s) / (fro2[a] + fro2[b])
    # unit Frobenius norm each: |A|=|B|=1, residual = 2 - 2 s / (|A||B|), denominator 2
    nrm.loc[a, b] = nrm.loc[b, a] = s / np.sqrt(fro2[a] * fro2[b])
    print(f"  {a:12s} {b:12s}  normalised {nrm.loc[a, b]:.3f}  raw {raw.loc[a, b]:.3f}"
          f"  [{time.time() - t0:.0f}s]", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "procrustes_codinggenes.pkl", "wb") as fh:
    pickle.dump({"normalised": nrm, "raw": raw, "n_pool": int(len(accs)),
                 "pool": "codinggenes", "spaces": SPACES}, fh)
nrm.round(4).to_csv(OUT / "procrustes_codinggenes.csv")
print("\nProcrustes score (unit-Frobenius, centred):")
print(nrm.round(3).to_string())
print(f"\nwrote {OUT / 'procrustes_codinggenes.pkl'} and .csv  [{time.time() - t0:.0f}s]")
