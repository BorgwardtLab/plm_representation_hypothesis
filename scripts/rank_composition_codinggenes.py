"""Neighbour composition by rank, coding-gene pool (one rep per gene per species).

For every query and every neighbour rank 1..10 of the cached Euclidean k-NN graph, the
neighbour is classed as
  ortholog        same GN symbol as the query (the query carries a GN symbol),
  other homolog   an MMseqs2 hit of the query in the pool-wide homolog graph
                  (poolwide_aa_rep_homolog_graph_ms5000, e < 1e-3, either direction),
                  but not an ortholog,
  neither         none of the above.
The three shares are averaged over the queries, per rank, for two query sets: the fully
conserved genes (five orthologs in the pool; the precision@k query set) and all proteins.

Inputs: .cache/nn_cache/{sp}_euclidean_codinggenes_k50.npz, .cache/pool_matrices/
codinggenes_accs.npy, the gene map and the homolog graph. Output: paper/data/
rank_composition_codinggenes.pkl and .csv.  Runs in well under a minute.
"""
import pickle
from pathlib import Path

import numpy as np
import os

import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
NN_CACHE = ROOT / ".cache/nn_cache"
ACCS_NPY = ROOT / ".cache/pool_matrices/codinggenes_accs.npy"
GENE_MAP = Path(os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data")) / "inputs" / "gene_one_per_gene_mapping.csv"
HOMOLOG_NPZ = ROOT / ".cache/mmseqs_pool/poolwide_aa_rep_homolog_graph_ms5000.npz"
OUT = ROOT / "paper/data/rank_composition_codinggenes"
SPACES = ["ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2", "ESM2-3B", "ESMC-300M", "ESMC-600M",
          "ProtT5", "ProstT5", "SaProt", "ProstT5-3Di"]
RANKS = 10
CATS = ["ortholog", "other homolog", "neither"]


def exclude_self(ix):
    """As in the source notebook: drop the query from its own list, then left-pack."""
    hit = ix == np.arange(len(ix))[:, None]
    if not hit.any():
        return ix
    ix = np.where(hit, -1, ix)
    return np.take_along_axis(ix, np.argsort(ix < 0, axis=1, kind="stable"), axis=1)


accs = np.load(ACCS_NPY)
n = len(accs)
rep = pd.read_csv(GENE_MAP).set_index("accession")
species = rep.loc[accs, "species"].to_numpy()
has_gn = rep.loc[accs, "has_gene"].to_numpy().astype(bool)
gene = np.where(has_gn, rep.loc[accs, "gene"].to_numpy().astype(object),
                np.array([f"__nogn:{a}" for a in accs], dtype=object))
gcode = pd.factorize(gene)[0]

sp_per_gene = {}
for g, s, h in zip(gene, species, has_gn):
    if h:
        sp_per_gene.setdefault(g, set()).add(s)
n_orth = np.array([len(sp_per_gene[g]) - 1 if h else 0 for g, h in zip(gene, has_gn)])
n_species = len(set(species))
full_c = n_orth == n_species - 1
QUERY_SETS = {"full_conserved": full_c, "all": np.ones(n, bool)}
print(f"pool {n:,} reps, {n_species} species; fully conserved genes: {int(full_c.sum()):,}")

with np.load(HOMOLOG_NPZ, allow_pickle=True) as z:
    ha = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in z["accs"]])
    hr, hc = z["row"], z["col"]
assert (ha == accs).all(), "homolog graph not in pool order"
H = sparse.csr_matrix((np.ones(len(hr), bool), (hr, hc)), shape=(n, n))
H = ((H + H.T) > 0).tocsr()                     # a hit in either direction counts
print(f"homolog graph: {H.nnz:,} undirected pairs")

comp = {q: {} for q in QUERY_SETS}
for sp in SPACES:
    with np.load(NN_CACHE / f"{sp}_euclidean_codinggenes_k50.npz") as z:
        assert (z["accs"] == accs).all(), f"{sp}: cache not in pool order"
        ix = exclude_self(z["idx"])[:, :RANKS]
    assert (ix >= 0).all()
    rows = np.repeat(np.arange(n), RANKS)
    is_orth = (gcode[ix] == gcode[:, None]) & has_gn[:, None]
    is_hom = np.asarray(H[rows, ix.ravel()]).reshape(n, RANKS) & ~is_orth
    is_nei = ~is_orth & ~is_hom
    for q, m in QUERY_SETS.items():
        comp[q][sp] = pd.DataFrame({"ortholog": is_orth[m].mean(0),
                                    "other homolog": is_hom[m].mean(0),
                                    "neither": is_nei[m].mean(0)},
                                   index=pd.RangeIndex(1, RANKS + 1, name="rank"))
    c = comp["full_conserved"][sp]
    print(f"  {sp:12s} rank1 orth {c.loc[1, 'ortholog']:.3f} | rank5 orth {c.loc[5, 'ortholog']:.3f}"
          f" | rank6 hom {c.loc[6, 'other homolog']:.3f} | rank10 neither {c.loc[10, 'neither']:.3f}")

out = {"composition": comp, "n_queries": {q: int(m.sum()) for q, m in QUERY_SETS.items()},
       "ranks": list(range(1, RANKS + 1)), "spaces": SPACES, "categories": CATS,
       "n_pool": n, "pool": "codinggenes", "homolog_graph": HOMOLOG_NPZ.name}
with open(f"{OUT}.pkl", "wb") as fh:
    pickle.dump(out, fh)
long = pd.concat({(q, sp): comp[q][sp] for q in comp for sp in SPACES},
                 names=["query_set", "space"]).reset_index()
long.to_csv(f"{OUT}.csv", index=False)
print(f"wrote {OUT}.pkl / .csv")
