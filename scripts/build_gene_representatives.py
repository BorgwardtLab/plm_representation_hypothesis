#!/usr/bin/env python3
"""Collapse the human + ape UniProt proteomes to one entry per gene.

Strategy: within each (species, gene) group, keep the **longest** sequence;
break ties by preferring a Swiss-Prot (reviewed, ``sp``) entry, then the
lexicographically smallest accession (deterministic).

Entries with no ``GN=`` gene name cannot be grouped; they are kept as
singletons and flagged ``has_gene=False`` so downstream code can include or
drop them explicitly.

The output is an **accession-keyed** table. Every PLM space in this project
(ProtT5, ESM-2, ProstT5-3Di) is indexed by the same UniProt accessions, so to
subsample a space to one-protein-per-gene you just intersect its accessions
with the representatives:

    rep = pd.read_csv(MAP_PATH)
    reps_strict = set(rep.loc[rep.rep_largest_per_gene & rep.has_gene, "accession"])
    df_sub = df[df["accession"].isin(reps_strict)]            # any space's score/df frame
    # or, keeping gene-less singletons too:
    reps_loose = set(rep.loc[rep.rep_largest_per_gene, "accession"])

Usage:
    python scripts/build_gene_representatives.py \
        --output $PLM_DATA_ROOT/inputs/gene_one_per_gene_mapping.csv
"""
import argparse
import os
import re

import pandas as pd

DATA_ROOT = os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data")
INPUT_DIR = f"{DATA_ROOT}/inputs"

# fasta file (relative to INPUT_DIR) -> species key used across the notebooks
SPECIES_FILES = {
    "human_proteome.fasta":                 "human",
    "ape_proteomes/pan_troglodytes.fasta":  "chimpanzee",
    "ape_proteomes/pan_paniscus.fasta":     "bonobo",
    "ape_proteomes/gorilla.fasta":          "gorilla",
    "ape_proteomes/pongo_abelii.fasta":     "orangutan",
    "ape_proteomes/nomascus_leucogenys.fasta": "gibbon",
}

_HEADER = re.compile(r"^>(?P<db>sp|tr)\|(?P<acc>[^|]+)\|(?P<entry>\S+)")
_GENE   = re.compile(r"\bGN=(\S+)")


def read_fasta(path, species):
    """Yield dicts of per-entry metadata (accession, entry, db, gene, length)."""
    rec = None
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if rec is not None:
                    yield rec
                m = _HEADER.match(line)
                if m:
                    acc, entry, db = m["acc"], m["entry"], m["db"]
                else:                                   # non-UniProt-style header
                    acc = line[1:].strip().split()[0]
                    entry, db = acc, "tr"
                g = _GENE.search(line)
                rec = {"species": species, "accession": acc, "entry": entry,
                       "db": db, "gene": g.group(1) if g else "", "seq_length": 0}
            elif rec is not None:
                rec["seq_length"] += len(line.strip())
        if rec is not None:
            yield rec


def build(input_dir):
    rows = []
    for rel, species in SPECIES_FILES.items():
        path = os.path.join(input_dir, rel)
        if not os.path.exists(path):
            print(f"  ! missing: {path}")
            continue
        n = 0
        for rec in read_fasta(path, species):
            rows.append(rec); n += 1
        print(f"  {species:12s} {n:>7,} entries  ({rel})")
    df = pd.DataFrame(rows)
    df["has_gene"] = df["gene"] != ""
    df["reviewed"] = df["db"] == "sp"

    # Representative per (species, gene): longest seq, then reviewed, then acc.
    df["rep_largest_per_gene"] = False
    named = df[df["has_gene"]].sort_values(
        ["seq_length", "reviewed", "accession"], ascending=[False, False, True])
    rep_idx = named.groupby(["species", "gene"], sort=False).head(1).index
    df.loc[rep_idx, "rep_largest_per_gene"] = True
    # gene-less entries are their own singletons (kept, but flagged has_gene=False)
    df.loc[~df["has_gene"], "rep_largest_per_gene"] = True

    df["n_gene_entries"] = 1
    grp = df[df["has_gene"]].groupby(["species", "gene"])["accession"].transform("size")
    df.loc[df["has_gene"], "n_gene_entries"] = grp.values

    return df[["species", "accession", "entry", "db", "gene", "seq_length",
               "has_gene", "n_gene_entries", "rep_largest_per_gene"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=INPUT_DIR)
    ap.add_argument("--output",
                    default=os.path.join(INPUT_DIR, "gene_one_per_gene_mapping.csv"))
    args = ap.parse_args()

    print("Reading proteomes ...")
    df = build(args.input_dir)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nWrote {len(df):,} rows -> {args.output}")

    print("\nPer-species summary:")
    print(f"{'species':12s} {'entries':>8s} {'genes':>8s} {'reps(strict)':>12s} "
          f"{'no-GN':>7s}")
    for sp, d in df.groupby("species", sort=False):
        entries = len(d)
        genes   = d.loc[d.has_gene, "gene"].nunique()
        strict  = int((d.rep_largest_per_gene & d.has_gene).sum())
        nogn    = int((~d.has_gene).sum())
        print(f"{sp:12s} {entries:>8,} {genes:>8,} {strict:>12,} {nogn:>7,}")


if __name__ == "__main__":
    main()
