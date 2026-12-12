"""Run the pipeline for one embedding variant and one metric.

    python -m zca_control.run --variant raw --metric euclidean
    python -m zca_control.run --variant zca --metric euclidean cosine

Steps per (variant, metric): k-NN (top 50, cached under results_zca/nn_cache), mutual k-NN
under the three candidate sets, ortholog precision / recall, Pfam transfer + confidence
AUROCs + PLM ensemble, linear CKA (metric independent; computed with the Euclidean run) with
the five-family permutation test, and the Mantel correlation. Output:
results_zca/<variant>/<metric>/results.pkl plus CSV tables, and timing.csv.
"""
import argparse
import pickle
import time

import numpy as np
import pandas as pd

from . import cka as cka_mod
from . import mknn as mknn_mod
from . import transfer as transfer_mod
from . import whiten as whiten_mod
from .data import METRICS, RESULTS, SPACES, VARIANTS, Pool, knn_idx, load_matrix


def run_one(variant, metric, pool, do_cka):
    out_dir = RESULTS / variant / metric
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = []
    R = {"variant": variant, "metric": metric, "spaces": SPACES}

    idx = {}
    for sp in SPACES:
        t0 = time.time()
        idx[sp] = knn_idx(variant, metric, sp, pool)
        timing.append({"step": "knn", "space": sp, "seconds": round(time.time() - t0, 1),
                       "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})
        print(f"  k-NN {sp:12s} [{timing[-1]['seconds']}s, peak {timing[-1]['peak_rss_gb']} GB]",
              flush=True)
        if (idx[sp] < 0).all(1).any():
            raise RuntimeError(f"{sp}: a row has no neighbours after self-exclusion")

    t0 = time.time()
    R["mknn"] = mknn_mod.mutual_knn_cond3(idx, pool)
    timing.append({"step": "mutual_knn", "space": "all", "seconds": round(time.time() - t0, 1),
                   "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})
    for cn, T in R["mknn"]["cat"].items():
        v = T.values
        if (v <= 0).any() or (v >= 1).any():
            raise RuntimeError(f"implausible mutual k-NN under '{cn}': min {v.min()}, max {v.max()}")

    t0 = time.time()
    R["prec_at_k"], R["rec_at_k"] = mknn_mod.precision_recall(idx, pool)
    timing.append({"step": "precision_recall", "space": "all",
                   "seconds": round(time.time() - t0, 1),
                   "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})

    t0 = time.time()
    emb = {sp: load_matrix(variant, sp) for sp in SPACES}
    R["transfer"], R["ensemble"], R["per_q"] = transfer_mod.run(idx, pool, emb, metric)
    timing.append({"step": "transfer", "space": "all", "seconds": round(time.time() - t0, 1),
                   "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})
    R["transfer"].to_csv(out_dir / "transfer_summary.csv", index=False)
    R["ensemble"].to_csv(out_dir / "ensemble.csv", index=False)

    if do_cka:
        t0 = time.time()
        R["cka"] = cka_mod.cka_matrix(emb)
        R["cka"].to_csv(out_dir / "cka.csv")
        R["cka_perm"] = {"mean": cka_mod.family_permutation_test(R["cka"], stat=np.mean),
                         "median": cka_mod.family_permutation_test(R["cka"], stat=np.median)}
        timing.append({"step": "cka", "space": "all", "seconds": round(time.time() - t0, 1),
                       "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})
    else:
        with open(RESULTS / variant / "euclidean" / "results.pkl", "rb") as fh:
            R["cka"] = pickle.load(fh)["cka"]
    t0 = time.time()
    R["mantel"] = cka_mod.mantel(R["cka"], R["mknn"]["pair"]["all homologs masked"])
    timing.append({"step": "mantel", "space": "all", "seconds": round(time.time() - t0, 1),
                   "peak_rss_gb": round(whiten_mod.peak_rss_gb(), 2)})

    pd.DataFrame(timing).to_csv(out_dir / "timing.csv", index=False)
    for cn, T in R["mknn"]["cat"].items():
        T.to_csv(out_dir / f"mknn_cat_{cn.replace(' ', '_')}.csv")
    pd.DataFrame(R["prec_at_k"]).to_csv(out_dir / "precision_at_k.csv", index=False)
    pd.DataFrame(R["rec_at_k"]).to_csv(out_dir / "recall_at_k.csv", index=False)
    with open(out_dir / "results.pkl", "wb") as fh:
        pickle.dump(R, fh)
    print(f"wrote {out_dir}/results.pkl", flush=True)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--metric", nargs="+", choices=METRICS, default=["euclidean"])
    ap.add_argument("--whiten-only", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    pool = Pool()
    print(f"pool {pool.n:,}; queries {len(pool.queries):,}; "
          f"ortholog-group fit rows {len(pool.ortho_fit_rows()):,}", flush=True)
    if a.variant != "raw":
        whiten_mod.run([a.variant], pool)
    if a.whiten_only:
        return
    for metric in a.metric:
        print(f"== {a.variant} / {metric} ==", flush=True)
        run_one(a.variant, metric, pool, do_cka=(metric == "euclidean"))
    print(f"total {time.time() - t_all:.0f}s, peak RSS {whiten_mod.peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
