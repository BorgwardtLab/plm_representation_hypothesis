"""Step 3: summary table (raw vs ZCA vs all-but-the-top, plus the sensitivity variant and
the cosine runs where present), per-model table, and the list of numbers that moved.

    python -m zca_control.summarize
"""
import pickle

import numpy as np
import pandas as pd

from .data import CONDS, LOW_HOM, ORDER, RESULTS, SPACES, VARIANTS, METRICS

CAT_ROWS = {"seq/seq": "sequence / sequence", "seq/AA+3Di": "sequence / AA+3Di",
            "seq/3Di": "sequence / structure (3Di)"}
MK_CONDS = ["all proteins", "orthologs masked", "all homologs masked"]
TR_CONDS = CONDS
SIG = {"agreement": "AUROC_consensus", "own distance": "AUROC_own_dist",
       "own relative distance": "AUROC_own_reldist", "homolog count": "AUROC_degree"}
MOVE = {"overlap": 0.05, "AUROC": 0.05, "F1": 2.0, "CKA": 0.05, "rho": 0.05}


def load(variant, metric):
    p = RESULTS / variant / metric / "results.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


def summary_rows(R):
    rows = {}
    pm = R["cka_perm"]["mean"]
    rows[("CKA", "mean within-family", "")] = pm["within"]
    rows[("CKA", "mean cross-family", "")] = pm["cross"]
    rows[("CKA", "within - cross, exact p", "")] = pm["p_exact"]
    for cn in MK_CONDS:
        T = R["mknn"]["cat"][cn]
        for short, col in CAT_ROWS.items():
            rows[("mutual k-NN @10", short, cn)] = float(T.loc[10, col])
        F = R["mknn"]["family"][cn]
        rows[("mutual k-NN @10", "within-family", cn)] = float(F.loc[10, "within"])
        rows[("mutual k-NN @10", "cross-family", cn)] = float(F.loc[10, "cross"])
    for _, e in R["ensemble"].iterrows():
        cn = e["condition"]
        rows[("Pfam F1 (%)", "median single PLM", cn)] = e["single_median_F1_%"]
        rows[("Pfam F1 (%)", "best single PLM", cn)] = e["single_best_F1_%"]
        rows[("Pfam F1 (%)", "PLM ensemble", cn)] = e["ensemble_F1_%"]
    S = R["transfer"]
    s = S[S.condition == "homologs masked"]
    for name, col in SIG.items():
        rows[(f"AUROC, <= {LOW_HOM} homologs, homologs masked", f"{name} (median PLM)", "")] = \
            float(s[f"{col}_le{LOW_HOM}hom"].median())
    rows[("Mantel rho (CKA vs masked mutual k-NN @10)", "all pairs", "")] = R["mantel"]["all"]["rho"]
    rows[("Mantel rho (CKA vs masked mutual k-NN @10)", "cross-family pairs", "")] = R["mantel"]["cross"]["rho"]
    return rows


def main():
    runs = {(v, m): load(v, m) for v in VARIANTS for m in METRICS}
    runs = {k: r for k, r in runs.items() if r is not None}
    cols = {}
    for (v, m), R in runs.items():
        if "cka_perm" not in R:                       # CKA is metric independent: from the
            R["cka_perm"] = runs[(v, "euclidean")]["cka_perm"]   # variant's Euclidean run
        cols[f"{v} / {m}"] = summary_rows(R)
    T = pd.DataFrame(cols)
    T.index = pd.MultiIndex.from_tuples(T.index, names=["block", "row", "candidate set"])
    T.to_csv(RESULTS / "summary_table.csv")

    # per-model table
    chk = pd.read_csv(RESULTS / "whitening_checks.csv")
    chk = chk[chk.variant == "zca"].set_index("space")
    pm_rows = []
    for sp in ORDER:
        r = {"space": sp, "d": int(chk.loc[sp, "d"]),
             "participation_ratio": chk.loc[sp, "participation_ratio"],
             "pc1_var_share": chk.loc[sp, "pc1_var_share"]}
        for (v, m), R in runs.items():
            for cn in TR_CONDS:
                e = R["ensemble"][R["ensemble"].condition == cn].iloc[0]
                r[f"F1 {v}/{m} [{cn}]"] = e[f"F1_{sp}"]
        pm_rows.append(r)
    PM = pd.DataFrame(pm_rows)
    PM.to_csv(RESULTS / "per_model_table.csv", index=False)

    # what moved vs raw / euclidean
    base = T["raw / euclidean"]
    moved = []
    for col in T.columns:
        if col == "raw / euclidean":
            continue
        for key, v in T[col].items():
            b = base[key]
            kind = ("F1" if key[0].startswith("Pfam") else "AUROC" if key[0].startswith("AUROC")
                    else "overlap" if key[0].startswith("mutual") else "rho" if "Mantel" in key[0]
                    else "CKA")
            if "exact p" in key[1]:
                continue
            if abs(v - b) > MOVE[kind]:
                moved.append({"run": col, "block": key[0], "row": key[1], "candidate set": key[2],
                              "raw": b, "value": v, "delta": v - b})
    MV = pd.DataFrame(moved)
    MV.to_csv(RESULTS / "moved.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string())
    print("\n== per model ==")
    print(PM.round(3).to_string(index=False))
    print(f"\n== moved beyond threshold vs raw / euclidean: {len(MV)} ==")
    if len(MV):
        print(MV.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
