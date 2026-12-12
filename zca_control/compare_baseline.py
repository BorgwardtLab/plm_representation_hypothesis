"""Step 0: does the raw / Euclidean run reproduce the saved numbers?

Compares results_zca/raw/euclidean/results.pkl with paper/data/main_figures_data.pkl
(mutual k-NN by category under the three candidate sets, ortholog precision / recall,
linear CKA, Mantel rho), paper/data/main_fig4_data.pkl (transfer coverage, accuracy and the
eight AUROCs per space and condition) and paper/data/label_vote_data.pkl (single-PLM and
ensemble F1 on the common queries). Prints the largest absolute difference per quantity and
exits non-zero if any exceeds its tolerance.
"""
import pickle
import sys

import numpy as np
import pandas as pd

from .data import CONDS, RESULTS, SPACES

TOL = {"mutual k-NN": 1e-6, "precision@k": 1e-6, "recall@k": 1e-6, "CKA": 2e-3,
       "transfer coverage / accuracy (%)": 1e-6, "AUROC": 1e-6, "F1 (%)": 1e-6,
       "Mantel rho": 1e-6}
COND_MAP = {"all proteins": "all proteins", "orthologs masked": "orthologs masked",
            "all homologs masked": "all homologs masked"}


def main():
    with open(RESULTS / "raw/euclidean/results.pkl", "rb") as fh:
        R = pickle.load(fh)
    with open("paper/data/main_figures_data.pkl", "rb") as fh:
        D = pickle.load(fh)
    with open("paper/data/main_fig4_data.pkl", "rb") as fh:
        D4 = pickle.load(fh)["label_sets"]["pfam"]
    with open("paper/data/label_vote_data.pkl", "rb") as fh:
        LV = pickle.load(fh)["label_sets"]["pfam"]["full"]
    rows = []

    def add(name, diffs):
        d = float(np.nanmax(np.abs(np.asarray(diffs, float)))) if len(diffs) else np.nan
        rows.append({"quantity": name, "max_abs_diff": d, "tolerance": TOL[name],
                     "ok": bool(d <= TOL[name])})

    diffs = []
    for cn in COND_MAP:
        a, b = R["mknn"]["cat"][cn], D["mknn_cond3"][cn]
        for c in b.columns:
            diffs.append(a[c].to_numpy() - b[c].to_numpy())
    add("mutual k-NN", np.concatenate(diffs))
    add("precision@k", np.concatenate([R["prec_at_k"][s] - D["prec_at_k"][s] for s in SPACES]))
    add("recall@k", np.concatenate([R["rec_at_k"][s] - D["rec_at_k"][s] for s in SPACES]))
    C0 = D["cka_all"].loc[R["cka"].index, R["cka"].columns]
    add("CKA", (R["cka"].to_numpy() - C0.to_numpy()).ravel())

    S, S0 = R["transfer"], D4["summary"]
    key = ["condition", "space"]
    M = S.merge(S0, on=key, suffixes=("", "_0"))
    assert len(M) == len(S) == 33
    add("transfer coverage / accuracy (%)",
        np.concatenate([M["coverage_%"] - M["coverage_%_0"], M["acc_top1_%"] - M["acc_top1_%_0"]]))
    auc_cols = [c for c in S0.columns if c.startswith("AUROC_")]
    add("AUROC", np.concatenate([M[c] - M[f"{c}_0"] for c in auc_cols]))

    f1 = []
    for _, r in R["ensemble"].iterrows():
        cond = r["condition"]
        e0 = LV[(LV.condition == cond) & (LV.predictor == "label vote")]["F1_%"].iloc[0]
        f1.append(r["ensemble_F1_%"] - e0)
        for s in SPACES:
            s0 = LV[(LV.condition == cond) & (LV.predictor == s)]["F1_%"].iloc[0]
            f1.append(r[f"F1_{s}"] - s0)
    add("F1 (%)", f1)
    # all pairs only: the saved cross-family rho uses the figure's three-family grouping
    # (41 cross pairs); this control uses five families (43), so that value is not comparable
    add("Mantel rho", [R["mantel"]["all"]["rho"] - D["mantel_e"]["all"]["rho"]])

    T = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(T.to_string(index=False))
    T.to_csv(RESULTS / "baseline_reproduction.csv", index=False)
    if not T.ok.all():
        print("\nBASELINE NOT REPRODUCED -- stop and report")
        sys.exit(1)
    print("\nraw baseline reproduced")


if __name__ == "__main__":
    main()
