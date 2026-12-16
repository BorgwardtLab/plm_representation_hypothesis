#!/usr/bin/env python3
"""
Ensembl Compara orthology vs gene-symbol matching, on the current coding-gene pool.

Read-only check: the pool and every notebook cache stay as they are. For the strict pool
(one representative per gene symbol per species, `accs_cg`), it maps each accession to its
Ensembl gene (BioMart UniProt xrefs), takes the Compara orthologs between the six species,
maps them back onto pool accessions, and compares the resulting cross-species ortholog
pairs with the symbol-matched pairs used so far.

Reports, per species:
  - pool proteins with an Ensembl gene
  - pool proteins with >= 1 symbol-matched partner / >= 1 Ensembl ortholog (all types, 1:1)
and, over all cross-species pairs in the pool:
  - symbol pairs confirmed by Ensembl, Ensembl pairs not symbol-matched, and the overlap
    restricted to proteins that both have an Ensembl gene (the fair comparison)

BioMart downloads are cached as TSVs under <data root>/inputs/ensembl_compara
(falls back to .cache/ensembl_compara); delete them to re-pull.

Usage:
    python scripts/check_ensembl_orthology.py
"""

import itertools
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

POOL_ACCS = Path(".cache/pool_matrices/codinggenes_accs.npy")      # strict pool (accs_cg)
DATA_ROOT = Path(os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data"))
GENE_MAP  = str(DATA_ROOT / "inputs" / "gene_one_per_gene_mapping.csv")
CACHE     = ((DATA_ROOT / "inputs" / "ensembl_compara")
             if (DATA_ROOT / "inputs").exists() else Path(".cache/ensembl_compara"))
MART      = "https://www.ensembl.org/biomart/martservice"

# pool species key -> Ensembl BioMart short name
ENS = {"human": "hsapiens", "chimpanzee": "ptroglodytes", "bonobo": "ppaniscus",
       "gorilla": "ggorilla", "orangutan": "pabelii", "gibbon": "nleucogenys"}

QUERY = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
         '<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" '
         'completionStamp="1" datasetConfigVersion="0.6">'
         '<Dataset name="{ds}" interface="default">{attrs}</Dataset></Query>')


def biomart(dataset, attrs, out, retries=3):
    """Run one BioMart query (TSV) and cache it; checks the completion stamp."""
    if out.exists():
        return pd.read_csv(out, sep="\t", dtype=str)
    xml = QUERY.format(ds=dataset, attrs="".join(f'<Attribute name="{a}"/>' for a in attrs))
    url = f"{MART}?{urllib.parse.urlencode({'query': xml})}"     # Ensembl's mart rejects POST (405)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=900) as r:
                text = r.read().decode()
            lines = text.rstrip("\n").split("\n")
            if lines[-1].strip() != "[success]":
                raise IOError(f"incomplete response ({lines[-1][:80]!r})")
            df = pd.read_csv(StringIO("\n".join(lines[:-1])), sep="\t", dtype=str)
            df.columns = attrs
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, sep="\t", index=False)
            return df
        except Exception as err:                       # network hiccups, truncated replies
            print(f"    {dataset} attempt {attempt} failed: {err}")
            time.sleep(20 * attempt)
    raise RuntimeError(f"BioMart query failed: {dataset} {attrs}")


def main():
    accs = np.load(POOL_ACCS)
    pool = set(accs)
    rep = pd.read_csv(GENE_MAP, usecols=["species", "accession", "gene"])
    rep = rep[rep.accession.isin(pool)].drop_duplicates("accession")
    sp_of, sym_of = dict(zip(rep.accession, rep.species)), dict(zip(rep.accession, rep.gene))
    missing = pool - set(sp_of)
    assert not missing, f"{len(missing)} pool accessions not in the gene map"
    print(f"pool: {len(pool):,} proteins | cache: {CACHE}")

    # -- 1. UniProt accession <-> Ensembl gene, per species -----------------------------
    acc2gene, gene2acc = defaultdict(set), defaultdict(set)
    for sp, short in ENS.items():
        ds = f"{short}_gene_ensembl"
        for col in ("uniprotswissprot", "uniprotsptrembl"):
            print(f"  xref   {sp:10s} {col}", flush=True)
            x = biomart(ds, ["ensembl_gene_id", col], CACHE / f"xref_{short}_{col}.tsv").dropna()
            for g, a in zip(x.ensembl_gene_id, x[col]):
                if a in pool and sp_of[a] == sp:
                    acc2gene[a].add(g)
                    gene2acc[g].add(a)

    # -- 2. Compara orthologs between every pair of species ------------------------------
    ens_pairs = {}                                     # frozenset({acc1, acc2}) -> orthology type
    for sp_a, sp_b in itertools.combinations(ENS, 2):
        a, b = ENS[sp_a], ENS[sp_b]
        print(f"  ortho  {sp_a:10s} - {sp_b}", flush=True)
        h = biomart(f"{a}_gene_ensembl",
                    ["ensembl_gene_id", f"{b}_homolog_ensembl_gene", f"{b}_homolog_orthology_type"],
                    CACHE / f"ortho_{a}_{b}.tsv").dropna()
        for ga, gb, t in h.itertuples(index=False):
            for xa in gene2acc.get(ga, ()):
                for xb in gene2acc.get(gb, ()):
                    ens_pairs[frozenset((xa, xb))] = t

    # -- 3. symbol-matched pairs (same symbol, different species) ------------------------
    by_sym = defaultdict(list)
    for a in pool:
        by_sym[sym_of[a]].append(a)
    sym_pairs = {frozenset(p) for grp in by_sym.values() if len(grp) > 1
                 for p in itertools.combinations(grp, 2) if sp_of[p[0]] != sp_of[p[1]]}

    # -- 4. report ---------------------------------------------------------------------
    def partners(pairs):
        has = set()
        for p in pairs:
            has |= p
        return has

    has_sym, has_ens = partners(sym_pairs), partners(ens_pairs)
    has_ens11 = partners(p for p, t in ens_pairs.items() if t == "ortholog_one2one")
    rows = []
    for sp in ENS:
        members = [a for a in pool if sp_of[a] == sp]
        n = len(members)
        rows.append({"species": sp, "pool": n,
                     "ensembl_gene_%": 100 * np.mean([a in acc2gene for a in members]),
                     "symbol_partner_%": 100 * np.mean([a in has_sym for a in members]),
                     "ensembl_ortholog_%": 100 * np.mean([a in has_ens for a in members]),
                     "ensembl_1to1_%": 100 * np.mean([a in has_ens11 for a in members])})
    pd.set_option("display.width", 160)
    print("\n== per species: share of pool proteins with ... ==")
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    both_mapped = {p for p in sym_pairs if all(x in acc2gene for x in p)}
    E = set(ens_pairs)
    types = pd.Series(list(ens_pairs.values())).value_counts()
    print("\n== cross-species pairs in the pool ==")
    print(f"symbol-matched pairs           {len(sym_pairs):>10,}")
    print(f"Ensembl ortholog pairs         {len(E):>10,}   " + ", ".join(f"{k.replace('ortholog_', '')}: {v:,}" for k, v in types.items()))
    print(f"in both                        {len(sym_pairs & E):>10,}")
    print(f"symbol only                    {len(sym_pairs - E):>10,}")
    print(f"Ensembl only                   {len(E - sym_pairs):>10,}")
    print(f"symbol pairs with both proteins mapped to Ensembl: {len(both_mapped):,}; "
          f"confirmed by Compara: {100 * len(both_mapped & E) / max(len(both_mapped), 1):.1f}%")
    print(f"Jaccard(symbol, Ensembl)       {len(sym_pairs & E) / len(sym_pairs | E):.3f}")


if __name__ == "__main__":
    main()
