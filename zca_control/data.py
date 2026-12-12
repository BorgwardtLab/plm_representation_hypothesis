"""Pool, labels, masks and embedding matrices shared by every step of the ZCA control.

Everything is read from the same caches the notebooks use, in the same order (accs_cg),
so the raw run reproduces the saved numbers and the whitened runs differ by whitening only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from helper_functions import (load_or_build_nn_cache, load_or_build_pickle,     # noqa: E402
                              load_or_fetch_pfam_domains)

POOL_TAG = "codinggenes"
MAT_CACHE = ROOT / ".cache/pool_matrices"
GENE_MAP = Path("/Volumes/pool-xenos/Data/inputs/gene_one_per_gene_mapping.csv")
HOMOLOG_NPZ = ROOT / ".cache/mmseqs_pool/poolwide_aa_rep_homolog_graph_ms5000.npz"
AF_ALL_PATH = "/Volumes/pool-xenos/Results/alphafold_plddt_all_species.csv"
RESULTS = ROOT / "results_zca"

# cache-key order of the source notebooks (SPACES + [SP_3B]); SPACES_T of the transfer cell
SPACES = ["ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2", "ESMC-300M", "ESMC-600M", "ProtT5",
          "ProstT5", "ProstT5-3Di", "SaProt", "ESM2-3B"]
# display order (ESM2 ladder in size order), as SPACES_CKA / ORDER in the figures
ORDER = ["ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2", "ESM2-3B", "ESMC-300M", "ESMC-600M",
         "ProtT5", "ProstT5", "SaProt", "ProstT5-3Di"]
MOD = {"ESM2-8M": "sequence", "ESM2-35M": "sequence", "ESM2-150M": "sequence",
       "ESM2": "sequence", "ESMC-300M": "sequence", "ESMC-600M": "sequence",
       "ProtT5": "sequence", "ProstT5": "AA+3Di", "ProstT5-3Di": "structure (3Di)",
       "SaProt": "AA+3Di", "ESM2-3B": "sequence"}
# five families: ProtT5 separate from ProstT5 / ProstT5-3Di; SaProt on its own
FAMILY5 = {**{m: "ESM2" for m in ["ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2", "ESM2-3B"]},
           "ESMC-300M": "ESM-C", "ESMC-600M": "ESM-C", "ProtT5": "ProtT5",
           "ProstT5": "ProstT5", "ProstT5-3Di": "ProstT5", "SaProt": "SaProt"}
MOD_RANK = {"sequence": 0, "AA+3Di": 1, "structure (3Di)": 2}
KS = list(range(1, 11))
K_PROBE = 50
K_T = 10
LOW_HOM = 10
CONDS = ["all candidates", "orthologs masked", "homologs masked"]
VARIANTS = ["raw", "zca", "zca_orthofit", "abtt"]
METRICS = ["euclidean", "cosine"]


def pair_cat(a, b):
    """Modality pairing label as in the source notebooks ('sequence / AA+3Di', ...)."""
    x, y = sorted((MOD[a], MOD[b]), key=MOD_RANK.get)
    return f"{x} / {y}"


def exclude_self(ix):
    """Drop the query's own index from its neighbour list, then left-pack (notebook copy)."""
    hit = ix == np.arange(len(ix))[:, None]
    if not hit.any():
        return ix
    ix = np.where(hit, -1, ix)
    return np.take_along_axis(ix, np.argsort(ix < 0, axis=1, kind="stable"), axis=1)


class Pool:
    """Accessions, gene codes, species, homolog graph, Pfam labels and pLDDT of the pool."""

    def __init__(self):
        self.accs = np.load(MAT_CACHE / f"{POOL_TAG}_accs.npy")
        self.n = len(self.accs)
        rep = pd.read_csv(GENE_MAP).set_index("accession")
        self.species = rep.loc[self.accs, "species"].to_numpy()
        self.has_gn = rep.loc[self.accs, "has_gene"].to_numpy().astype(bool)
        gene = rep.loc[self.accs, "gene"].to_numpy().astype(object)
        self.gene = np.where(self.has_gn, gene, np.array([f"__nogn:{a}" for a in self.accs],
                                                         dtype=object))
        self.gcode = pd.factorize(self.gene)[0]                  # unique per no-GN entry
        gid = pd.factorize(pd.Series(self.gene, dtype=object).fillna(""))[0]
        self.gid = np.where(self.has_gn, gid, -1)                # transfer cell's gid
        self.groups = pd.factorize(np.where(self.has_gn, self.gene,
                                            np.asarray(self.accs, dtype=object)))[0]
        self.species_list = [s for s in ["human", "chimpanzee", "bonobo", "gorilla",
                                         "orangutan", "gibbon"] if s in set(self.species)]
        spg = {}
        for g, s, h in zip(self.gene, self.species, self.has_gn):
            if h:
                spg.setdefault(g, set()).add(s)
        self.n_orth = np.array([len(spg[g]) - 1 if h else 0
                                for g, h in zip(self.gene, self.has_gn)])
        self.full_c = self.n_orth == len(self.species_list) - 1
        self.has_o = self.n_orth > 0

        with np.load(HOMOLOG_NPZ, allow_pickle=True) as z:
            ha = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in z["accs"]])
            hr, hc = z["row"], z["col"]
        assert ha.shape == self.accs.shape and (ha == self.accs).all()
        # comparing notebook: every reported hit, directed (row = query); used by the mutual
        # k-NN "all homologs masked" mask
        self.H_dir = sparse.csr_matrix((np.ones(len(hr), bool), (hr, hc)), shape=(self.n,) * 2)
        self.H_dir.sum_duplicates()
        # disagreement notebook (_H_i): self-hits dropped, then symmetrised (Hs); used by the
        # transfer masks and by the homolog degree
        off = hr != hc
        H_i = sparse.csr_matrix((np.ones(int(off.sum()), np.float32), (hr[off], hc[off])),
                                shape=(self.n,) * 2)
        self.Hs = ((H_i + H_i.T) > 0).tocsr()
        self.hom_deg = np.diff(self.Hs.indptr)
        self.logdeg = np.log1p(self.hom_deg)
        self.low_hom = self.logdeg <= np.log1p(LOW_HOM)

        pf = load_or_fetch_pfam_domains(list(self.accs))
        self.labels = [frozenset(str(d).split(".")[0] for d in (pf.get(a) or ()))
                       for a in self.accs]
        self.annotated = np.fromiter((bool(l) for l in self.labels), bool, self.n)
        self.queries = np.flatnonzero(self.annotated)

        def _build_plddt():
            af = pd.read_csv(AF_ALL_PATH)
            return (af.dropna(subset=["global_plddt"]).set_index("accession")["global_plddt"]
                    .astype(float).to_dict())
        acc2pl = load_or_build_pickle("human_protein_plddt_all",
                                      {"version": "v1", "source": "alphafold_plddt_all_species.csv"},
                                      _build_plddt, verbose=False)
        self.plddt = np.array([acc2pl.get(a, np.nan) for a in self.accs], float)

    def ortho_fit_rows(self):
        """One protein per ortholog group (lowest index), for the sensitivity whitening fit."""
        return np.unique(self.groups, return_index=True)[1]


def raw_matrix(sp):
    """Centred raw pool matrix (float32 memmap), as the notebooks' X[sp]."""
    return np.load(MAT_CACHE / f"{POOL_TAG}_{sp}.npy", mmap_mode="r")


def matrix_path(variant, sp):
    return RESULTS / "matrices" / f"{variant}_{sp}.npy"


def load_matrix(variant, sp):
    if variant == "raw":
        return raw_matrix(sp)
    return np.load(matrix_path(variant, sp), mmap_mode="r")


def knn_idx(variant, metric, sp, pool):
    """Top-50 neighbours (self excluded, left-packed) of every protein, via the shared cache
    helper. Raw / Euclidean reads the notebooks' own cache; everything else is built under
    results_zca/nn_cache. Cosine = Euclidean on L2-normalised rows (same ranking)."""
    if variant == "raw" and metric == "euclidean":
        r = load_or_build_nn_cache(f"{sp}_euclidean_{POOL_TAG}", pool.accs, raw_matrix(sp),
                                   K_PROBE, verbose=False)
    else:
        Xm = load_matrix(variant, sp)
        if metric == "cosine":
            Xm = np.asarray(Xm, dtype=np.float32)
            Xm = Xm / np.linalg.norm(Xm, axis=1, keepdims=True).clip(1e-12)
        r = load_or_build_nn_cache(f"{sp}_{metric}_{variant}_{POOL_TAG}", pool.accs, Xm, K_PROBE,
                                   cache_dir=str(RESULTS / "nn_cache"), verbose=False)
    return exclude_self(r["idx"])
