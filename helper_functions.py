"""
helper_functions.py
───────────────────
Reusable helpers for cross-species outlier-detection notebooks.

Functions
---------
fetch_top_outliers          – Top-N outlier table with UniProt metadata
enrich_outliers_per_species – Per-species g:Profiler ORA enrichment
plot_enrichment_heatmap     – Seaborn heatmap of shared enriched GO-BP terms
plot_gobp_frequency         – Species-stacked bar chart of GO-BP annotation frequency
"""

import os
import pickle
import time
from collections import Counter
from pathlib import Path

# Data root: every input, embedding and persistent cache lives under this directory.
# Override with the PLM_DATA_ROOT environment variable (see README).
DATA_ROOT = Path(os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

SP_GPROFILER = {
    "human": "hsapiens",
    "chimpanzee": "ptroglodytes",
    "bonobo": "ppaniscus",
    "gorilla": "ggorilla",
    "orangutan": "pabelii",
    "gibbon": "nleucogenys",
}

SP_NICE = {
    "human": "Human",
    "chimpanzee": "Chimpanzee",
    "bonobo": "Bonobo",
    "gorilla": "Gorilla",
    "orangutan": "Orangutan",
    "gibbon": "Gibbon",
}

# ─── Annotation cache paths ───────────────────────────────────────────────────
# Persistent on-disk cache of UniProt → Pfam domain sets.
# Primary: the data root (matches the embeddings location).
# Fallback: local cache under the repo so notebooks still work when the drive
# is not mounted. Both paths are checked by load_or_fetch_pfam_domains().
PFAM_CACHE_PATH_PRIMARY  = str(DATA_ROOT / "annotations/pfam_domains.pkl")
PFAM_CACHE_PATH_FALLBACK = str(Path(__file__).parent / ".cache" / "pfam_domains.pkl")

# CATH fold superfamilies are stored in UniProt as ``Gene3D`` cross-references.
CATH_CACHE_PATH_PRIMARY  = str(DATA_ROOT / "annotations/cath_domains.pkl")
CATH_CACHE_PATH_FALLBACK = str(Path(__file__).parent / ".cache" / "cath_domains.pkl")

# GO Biological Process terms (filtered by evidence code, see fetch_go_bp_batch).
GO_BP_CACHE_PATH_PRIMARY  = str(DATA_ROOT / "annotations/go_bp_terms.pkl")
GO_BP_CACHE_PATH_FALLBACK = str(Path(__file__).parent / ".cache" / "go_bp_terms.pkl")

# Local cache of the go-basic.obo ontology (≈40 MB, download-once).
GO_OBO_CACHE_PATH = str(Path(__file__).parent / ".cache" / "go-basic.obo")
GO_OBO_URL        = "http://purl.obolibrary.org/obo/go/go-basic.obo"

# kNN caches (per-PLM, per-k); stored as compressed .npz with self removed.
NN_CACHE_DIR_PRIMARY  = str(DATA_ROOT / "nn_cache")
NN_CACHE_DIR_FALLBACK = str(Path(__file__).parent / ".cache" / "nn_cache")


def _cache_candidates(filename, primary, fallback, cache_dir=None):
    """Where to write a two-location cache, and every place to look for it.

    The write location is unchanged: the pool drive when it is mounted, the
    local fallback when it is not. What this adds is that *both* locations are
    searched before anything is recomputed. A cache built while the share was
    down lands in the fallback; the next session with the share up would
    otherwise look only at the pool, find nothing, and silently rebuild it --
    which is minutes for a kNN graph and hours for an annotation fetch.

    An explicit ``cache_dir`` is an override and is used on its own.

    Returns
    -------
    (write_path, read_paths) : (Path, list[Path])
        ``read_paths`` is ordered: the write location first, the other second.
    """
    if cache_dir is not None:
        one = Path(cache_dir) / filename
        return one, [one]
    mounted = os.path.isdir(os.path.dirname(primary))
    write = Path(primary if mounted else fallback) / filename
    other = Path(fallback if mounted else primary) / filename
    return write, [write, other]

# Pfam family names (InterPro REST API), persistent cache.
PFAM_NAMES_CACHE_PATH_PRIMARY  = str(DATA_ROOT / "annotations/pfam_names.pkl")
PFAM_NAMES_CACHE_PATH_FALLBACK = str(Path(__file__).parent / ".cache" / "pfam_names.pkl")

# Evidence codes we trust: experimental + curator-asserted + phylogenetic.
# Excludes IEA (electronic, often derived from sequence similarity and thus
# circular w.r.t. sequence-trained PLMs), NAS, ND.
GO_TRUSTED_EVIDENCE = frozenset({
    "EXP", "IDA", "IPI", "IMP", "IGI", "IEP",
    "HTP", "HDA", "HMP", "HGI", "HEP",
    "TAS", "IC", "IBA",
})



# ═══════════════════════════════════════════════════════════════════════════════
# UniProt helpers
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_top_outliers(scores_df, species="human", top_n=10, space_name=""):
    """Fetch top-N outliers for a species, query UniProt for metadata, return table."""
    sub = scores_df[scores_df["species"] == species].head(top_n)
    accs = list(sub["accession"])

    acc_info = {}
    url = "https://rest.uniprot.org/uniprotkb/search"
    for i in range(0, len(accs), 50):
        chunk = accs[i : i + 50]
        query = " OR ".join(f"accession:{a}" for a in chunk)
        params = {
            "query": query,
            "fields": "accession,id,protein_name,length",
            "format": "json",
            "size": len(chunk),
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        for entry in resp.json().get("results", []):
            a = entry["primaryAccession"]
            ename = entry.get("uniProtkbId", a)
            sl = entry.get("sequence", {}).get("length", None)
            pname = entry.get("proteinDescription", {})
            if "recommendedName" in pname:
                desc = pname["recommendedName"]["fullName"]["value"]
            elif "submittedName" in pname:
                desc = pname["submittedName"][0]["fullName"]["value"]
            else:
                desc = "—"
            acc_info[a] = {
                "entry_name": ename,
                "length": int(sl) if sl else None,
                "description": desc,
            }
        time.sleep(0.3)

    tbl = sub[["accession", "entry_name", "outlier_score"]].copy()
    tbl["entry_name"] = tbl.apply(
        lambda r: acc_info.get(r["accession"], {}).get("entry_name", r["entry_name"])
        if r["entry_name"] == r["accession"]
        else r["entry_name"],
        axis=1,
    )
    tbl["outlier_score"] = tbl["outlier_score"].map(lambda x: f"{x:.2f}")
    tbl["length"] = tbl["accession"].map(
        lambda a: acc_info.get(a, {}).get("length")
    )
    tbl["description"] = tbl["accession"].map(
        lambda a: acc_info.get(a, {}).get("description", "—")
    )
    tbl = tbl.reset_index(drop=True)
    tbl.index = tbl.index + 1
    tbl.index.name = "Rank"
    return tbl


def _fetch_uniprot_go_bp(accessions, batch_size=100):
    """Query UniProt REST API for GO-BP annotations of a list of accessions."""
    url = "https://rest.uniprot.org/uniprotkb/search"
    go_map = {}
    for i in range(0, len(accessions), batch_size):
        chunk = accessions[i : i + batch_size]
        query = " OR ".join(f"accession:{a}" for a in chunk)
        params = {
            "query": query,
            "fields": "accession,go_p",
            "format": "json",
            "size": len(chunk),
        }
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        for entry in resp.json().get("results", []):
            acc = entry["primaryAccession"]
            terms = []
            for ref in entry.get("uniProtKBCrossReferences", []):
                if ref.get("database") == "GO":
                    gid = ref.get("id", "")
                    if gid.startswith("GO:"):
                        for prop in ref.get("properties", []):
                            if (
                                prop.get("key") == "GoTerm"
                                and prop["value"].startswith("P:")
                            ):
                                terms.append((gid, prop["value"][2:]))
            go_map[acc] = terms
        time.sleep(0.25)
    return go_map


# ═══════════════════════════════════════════════════════════════════════════════
# Enrichment analysis
# ═══════════════════════════════════════════════════════════════════════════════

def enrich_outliers_per_species(scores_df, k=1000, min_species=2,
                                space_label=""):
    """
    Run g:Profiler ORA enrichment per species on the top-k outlier proteins.

    Returns
    -------
    sp_results : dict[str, pd.DataFrame]
        Per-species enrichment DataFrames.
    conserved : dict[str, dict[str, float]]
        GO-BP terms enriched in ≥ *min_species* species.
        ``term_name → {species: p_value, …}``
    """
    gprofiler_url = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
    topk = scores_df.head(k)

    sp_results = {}
    print(f"\n{'═' * 72}")
    print(f"  {space_label} — Per-Species g:Profiler Enrichment (top-{k:,})")
    print(f"{'═' * 72}")
    print(
        f"  {'Species':<14s} {'#Outliers':>9s}  {'Organism':<16s}  {'#Enriched':>10s}"
    )
    print(f"  {'─' * 14} {'─' * 9} {'─' * 16} {'─' * 10}")

    for sp, org_id in SP_GPROFILER.items():
        sp_accs = list(topk[topk["species"] == sp]["accession"])
        if len(sp_accs) < 5:
            sp_results[sp] = pd.DataFrame()
            print(
                f"  {SP_NICE[sp]:<14s} {len(sp_accs):>9,}  "
                f"{org_id:<16s}  {'(skip)':>10s}"
            )
            continue

        payload = {
            "organism": org_id,
            "query": sp_accs,
            "sources": ["GO:BP"],
            "user_threshold": 0.05,
            "significance_threshold_method": "g_SCS",
            "no_iea": False,
        }
        resp = requests.post(gprofiler_url, json=payload, timeout=120)
        resp.raise_for_status()
        gp = resp.json()

        enriched = []
        for r in gp.get("result", []):
            if r.get("significant", False):
                enriched.append(
                    {
                        "GO_id": r["native"],
                        "name": r["name"],
                        "p_value": r["p_value"],
                        "term_size": r["term_size"],
                        "intersection_size": r["intersection_size"],
                        "query_size": r["query_size"],
                    }
                )
        edf = (
            pd.DataFrame(enriched).sort_values("p_value")
            if enriched
            else pd.DataFrame()
        )
        sp_results[sp] = edf
        print(
            f"  {SP_NICE[sp]:<14s} {len(sp_accs):>9,}  "
            f"{org_id:<16s}  {len(edf):>10}"
        )
        time.sleep(0.3)

    # Identify terms enriched in ≥ min_species species
    term_pvals = {}
    for sp, edf in sp_results.items():
        if len(edf) == 0:
            continue
        for _, row in edf.iterrows():
            term_pvals.setdefault(row["name"], {})[sp] = row["p_value"]

    conserved = {
        t: sps for t, sps in term_pvals.items() if len(sps) >= min_species
    }
    print(f"\n  {len(conserved)} GO-BP terms enriched in ≥ {min_species} species")
    return sp_results, conserved


# ═══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ═══════════════════════════════════════════════════════════════════════════════

def plot_enrichment_heatmap(sp_results, conserved, space_label="",
                            max_terms=25, ax=None):
    """
    Seaborn heatmap of GO-BP terms grouped by how many species share them
    (6/6 → 2/6), with tier separators and colorbar **below** the plot.
    """
    if not conserved:
        print("  No shared enriched terms to plot.")
        return

    active_sp = [
        s for s in SP_GPROFILER
        if len(sp_results.get(s, pd.DataFrame())) > 0
    ]
    n_active = len(active_sp)

    # Group terms by #species (descending)
    terms_by_tier = {}
    for t, sps in conserved.items():
        terms_by_tier.setdefault(len(sps), []).append(t)

    max_per_tier = max(3, max_terms // max(1, len(terms_by_tier)))
    term_order = []
    tier_boundaries = []
    for n_sp_tier in sorted(terms_by_tier.keys(), reverse=True):
        tier_terms = sorted(
            terms_by_tier[n_sp_tier],
            key=lambda t: min(conserved[t].values()),
        )
        tier_terms = tier_terms[:max_per_tier]
        tier_boundaries.append(
            (len(term_order), f"{n_sp_tier}/{n_active} species")
        )
        term_order.extend(tier_terms)
    term_order = term_order[:max_terms]

    # Build DataFrame
    heat_df = pd.DataFrame(
        np.nan,
        index=[t[:55] for t in term_order],
        columns=[SP_NICE[s] for s in active_sp],
    )
    for i, t in enumerate(term_order):
        for j, sp in enumerate(active_sp):
            if sp in conserved[t]:
                heat_df.iloc[i, j] = -np.log10(max(conserved[t][sp], 1e-300))

    # Plot
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(
            figsize=(max(6, n_active * 1.6), max(5, len(term_order) * 0.38))
        )

    sns.heatmap(
        heat_df,
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="white",
        square=False,
        cbar_kws={
            "orientation": "horizontal",
            "shrink": 0.6,
            "pad": 0.15,
            "label": r"$-\log_{10}$(p-value)",
        },
        annot=True,
        fmt=".1f",
        annot_kws={"fontsize": 7},
        mask=heat_df.isna(),
    )
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=9, rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)

    # Tier separators + labels
    for idx_tier, (row_start, tier_label) in enumerate(tier_boundaries):
        if row_start > 0:
            ax.axhline(row_start, color="black", lw=1.5, ls="-")
        row_end = (
            tier_boundaries[idx_tier + 1][0]
            if idx_tier + 1 < len(tier_boundaries)
            else len(term_order)
        )
        mid_y = (row_start + row_end) / 2
        ax.text(
            len(active_sp) + 0.15,
            mid_y,
            tier_label,
            fontsize=8,
            fontweight="bold",
            va="center",
            color="dimgray",
            clip_on=False,
        )

    ax.set_title(
        f"{space_label} — Shared Enriched GO-BP Terms (g:Profiler ORA)",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    # Print tier summary
    for n_sp_tier in sorted(terms_by_tier.keys(), reverse=True):
        print(
            f"    {n_sp_tier}/{n_active} species: "
            f"{len(terms_by_tier[n_sp_tier])} terms"
        )

    if own_fig:
        plt.tight_layout()
        plt.show()


def plot_gobp_frequency(scores_df, k=1000, space_label="",
                        max_terms=25, ax=None):
    """
    Species-stacked bar chart of the most frequent UniProt GO-BP annotations
    among the top-k outlier proteins.

    Returns
    -------
    go_map : dict[str, list[tuple]]
        ``accession → [(GO_id, term_name), …]``
    """
    topk = scores_df.head(k)
    all_accs = list(topk["accession"])
    all_species = list(topk["species"])
    acc_to_sp = dict(zip(all_accs, all_species))

    print(
        f"\n  Fetching UniProt GO-BP annotations for {len(all_accs):,} proteins …"
    )
    go_map = _fetch_uniprot_go_bp(all_accs)

    # Count per-term, per-species
    term_counter = Counter()
    term_sp_counter = {}
    for acc, terms in go_map.items():
        sp = acc_to_sp.get(acc, "unknown")
        for gid, tname in terms:
            term_counter[tname] += 1
            term_sp_counter.setdefault(tname, Counter())[sp] += 1

    # Remove very broad terms (≥ 40 % of annotated proteins)
    term_counter = {
        t: c for t, c in term_counter.items() if c < 0.4 * len(go_map)
    }

    n_annotated = sum(1 for v in go_map.values() if v)
    print(f"  {n_annotated} / {len(all_accs)} proteins annotated")
    print(f"  {len(term_counter)} unique GO-BP terms (broad terms removed)")

    # Plot
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(11, max(5, max_terms * 0.36)))

    top_terms_list = sorted(
        term_counter, key=term_counter.get, reverse=True
    )[:max_terms]
    top_terms_list.reverse()

    sp_order = list(SP_GPROFILER.keys())
    sp_colors = dict(zip(sp_order, sns.color_palette("husl", len(sp_order))))

    bottoms = np.zeros(len(top_terms_list))
    for sp in sp_order:
        vals = [
            term_sp_counter.get(t, Counter()).get(sp, 0) for t in top_terms_list
        ]
        ax.barh(
            range(len(top_terms_list)),
            vals,
            left=bottoms,
            color=sp_colors[sp],
            label=SP_NICE[sp],
            edgecolor="white",
            linewidth=0.3,
        )
        bottoms += np.array(vals)

    ax.set_yticks(range(len(top_terms_list)))
    ax.set_yticklabels([t[:55] for t in top_terms_list], fontsize=8)
    ax.set_xlabel(f"# Proteins (out of {n_annotated:,} annotated)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", title="Species", title_fontsize=8)
    ax.set_title(
        f"{space_label} — UniProt GO-BP Annotation Frequency (top-{k:,})",
        fontsize=10,
        fontweight="bold",
    )

    if own_fig:
        plt.tight_layout()
        plt.show()

    return go_map

def plot_topk_species_composition(outlier_scores, species_labels,
                                   species_counts, N_total,
                                   space_label="", top_ks=None):
    """
    Compute top-K species composition and plot horizontal bar charts.

    For each value in *top_ks*, counts how many of the top-K outlier proteins
    belong to each species and compares against the expected fraction (proportional
    to proteome size).  Returns the summary DataFrame.

    Parameters
    ----------
    outlier_scores : np.ndarray
        1-D array of outlier scores (higher = more outlier).
    species_labels : np.ndarray
        1-D array of species labels aligned with *outlier_scores*.
    species_counts : dict[str, int]
        ``{species_key: n_proteins}`` per species.
    N_total : int
        Total number of proteins.
    space_label : str
        Embedding-space name used in plot titles.
    top_ks : list[int], optional
        List of K values to evaluate (default ``[100, 1000]``).

    Returns
    -------
    pd.DataFrame
        One row per (top_k, species) with columns:
        ``top_k, species, count, fraction_pct, expected_pct, enrichment``.
    """
    if top_ks is None:
        top_ks = [100, 1000]

    top_idx = np.argsort(outlier_scores)[::-1]
    expected_frac = {sp: species_counts[sp] / N_total for sp in species_counts}

    rows = []
    for k in top_ks:
        top_species = species_labels[top_idx[:k]]
        unique, counts = np.unique(top_species, return_counts=True)
        sp_count = dict(zip(unique, counts))
        for sp in sorted(species_counts.keys()):
            c = sp_count.get(sp, 0)
            rows.append({
                "top_k": f"Top {k}",
                "species": SP_NICE.get(sp, sp),
                "count": c,
                "fraction_pct": 100 * c / k,
                "expected_pct": 100 * expected_frac[sp],
                "enrichment": ((c / k) / expected_frac[sp]
                               if expected_frac[sp] > 0 else 0),
            })

    topk_df = pd.DataFrame(rows)

    # ── Bar chart ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, len(top_ks), figsize=(7 * len(top_ks), 5))
    if len(top_ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, top_ks):
        sub = topk_df[topk_df["top_k"] == f"Top {k}"].sort_values(
            "fraction_pct", ascending=True
        )
        bars = ax.barh(
            sub["species"], sub["fraction_pct"],
            color=sns.color_palette("husl", len(sub)), edgecolor="white",
        )
        for idx_bar, (_, r) in enumerate(sub.iterrows()):
            bar = bars[idx_bar]
            y_bottom = bar.get_y()
            y_top = y_bottom + bar.get_height()
            ax.plot(
                [r["expected_pct"], r["expected_pct"]],
                [y_bottom, y_top],
                color="black", ls="--", lw=1.5, zorder=5,
                label="Expected (by proteome size)" if idx_bar == 0 else None,
            )
            ax.text(
                r["fraction_pct"] + 0.3, r["species"],
                f"{r['count']:.0f}  ({r['enrichment']:.2f}×)",
                va="center", fontsize=9,
            )
        ax.set_xlabel("% of top outliers")
        title = f"{space_label} — " if space_label else ""
        ax.set_title(f"{title}Species Composition — Top {k}")
        ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.show()

    return topk_df


def fetch_basic_annotations(accs, batch_size=100):
    """Fetch protein name + function comment from UniProt."""
    url = "https://rest.uniprot.org/uniprotkb/search"
    annotations = {}

    for i in range(0, len(accs), batch_size):
        chunk = accs[i:i + batch_size]
        query = " OR ".join(f"accession:{a}" for a in chunk)

        params = {
            "query": query,
            "fields": "accession,protein_name,cc_function",
            "format": "json",
            "size": len(chunk),
        }

        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()

        for entry in resp.json().get("results", []):
            acc = entry["primaryAccession"]

            # Protein name
            pname = ""
            if "proteinDescription" in entry:
                rec = entry["proteinDescription"].get("recommendedName", {})
                pname = rec.get("fullName", {}).get("value", "")

            # Function text
            func = ""
            for c in entry.get("comments", []):
                if c.get("commentType") == "FUNCTION":
                    texts = c.get("texts", [])
                    if texts:
                        func = texts[0].get("value", "")
                        break

            annotations[acc] = {
                "protein_name": pname,
                "function": func,
            }

        time.sleep(0.2)

    return annotations

def run_gprofiler_with_background(accs, label, organism="hsapiens"):
    url = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"

    payload = {
        "organism": organism,
        "query": accs,
        # "background": background,   
        "sources": ["GO:BP"],
        "user_threshold": 0.05,
        "significance_threshold_method": "g_SCS",
        "no_iea": False,
    }

    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    gp = resp.json()

    enriched = []
    for r in gp.get("result", []):
        if r.get("significant", False):
            enriched.append({
                "GO_id": r["native"],
                "name": r["name"],
                "p_value": r["p_value"],
                "term_size": r["term_size"],
                "intersection_size": r["intersection_size"],
                "query_size": r["query_size"],
                "precision": r["intersection_size"] / r["query_size"],
            })

    return pd.DataFrame(enriched).sort_values("p_value") if enriched else pd.DataFrame()

def plot_dotplot(ax, df, title):
    if df is None or len(df) == 0:
        ax.set_title(f"{title}\n(No enrichment)")
        ax.axis("off")
        return None

    df = df.head(20).copy()
    df["-log10(p)"] = -np.log10(df["p_value"].clip(lower=1e-300))
    df["gene_ratio"] = df["intersection_size"] / df["query_size"]

    sc = ax.scatter(
        df["gene_ratio"],
        range(len(df)),
        s=df["intersection_size"] * 6,
        c=df["-log10(p)"],
        cmap="RdYlBu_r",
        edgecolors="black",
        linewidths=0.5,
        alpha=0.85,
    )

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["name"].str[:55], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Gene ratio")
    ax.set_title(title)

    return sc

def fetch_pfam_domains_batch(accessions, batch_size=100):
    """Query UniProt REST API for the *set of Pfam domain IDs* per protein.

    Returns ``{accession: set(pfam_ids)}``. Accessions that the API returns
    with no Pfam cross-references are stored as empty sets (so we can tell
    "no domains" apart from "not yet fetched").
    """
    base = "https://rest.uniprot.org/uniprotkb/search"
    acc2pfam = {}

    n_batches = (len(accessions) + batch_size - 1) // batch_size
    for i in range(0, len(accessions), batch_size):
        batch = accessions[i:i+batch_size]
        query = " OR ".join(f"accession:{a}" for a in batch)
        params = {
            "query": query,
            "fields": "accession,xref_pfam",
            "format": "json",
            "size": str(len(batch)),
        }

        for attempt in range(3):
            try:
                resp = requests.get(base, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                returned = set()
                for entry in data.get("results", []):
                    acc = entry["primaryAccession"]
                    pfam_ids = set()
                    for xref in entry.get("uniProtKBCrossReferences", []):
                        if xref.get("database") == "Pfam":
                            pfam_ids.add(xref.get("id", ""))
                    acc2pfam[acc] = pfam_ids
                    returned.add(acc)
                # Mark accessions UniProt didn't return at all as empty too,
                # so we don't keep retrying them on every cache load.
                for a in batch:
                    acc2pfam.setdefault(a, set())
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  ⚠ Failed batch {i//batch_size}: {e}")

        if (i // batch_size) % 20 == 0:
            print(f"  batch {i//batch_size + 1}/{n_batches}  "
                  f"({len(acc2pfam):,} fetched)")
        time.sleep(0.15)  # rate-limit

    return acc2pfam


def load_or_fetch_pfam_domains(accessions, cache_path=None, batch_size=100,
                                verbose=True):
    """Persistent on-disk cache for UniProt → Pfam domain sets.

    Loads existing annotations from ``cache_path`` (a pickle file mapping
    ``accession -> set(pfam_ids)``), fetches only the missing accessions from
    UniProt, and writes the merged dictionary back to disk so subsequent runs
    are instant.

    Parameters
    ----------
    accessions : iterable of str
        UniProt accessions we want Pfam annotations for.
    cache_path : str or None
        Path to the pickle cache. Defaults to ``PFAM_CACHE_PATH_PRIMARY`` if
        its parent directory exists (i.e. the pool drive is mounted),
        otherwise ``PFAM_CACHE_PATH_FALLBACK``.
    batch_size : int
        Batch size for the UniProt REST query.

    Returns
    -------
    dict[str, set[str]]
        Subset of the cache restricted to the requested accessions.
    """
    if cache_path is None:
        primary_dir = os.path.dirname(PFAM_CACHE_PATH_PRIMARY)
        cache_path = (PFAM_CACHE_PATH_PRIMARY
                      if os.path.isdir(primary_dir)
                      else PFAM_CACHE_PATH_FALLBACK)

    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
            if verbose:
                print(f"  Loaded {len(cache):,} cached Pfam annotations"
                      f" from {cache_path}")
        except Exception as e:
            print(f"  ⚠ Could not read Pfam cache ({e}); starting fresh.")

    requested = list(dict.fromkeys(accessions))  # de-dupe, keep order
    missing = [a for a in requested if a not in cache]

    if missing:
        if verbose:
            print(f"  Fetching {len(missing):,} missing accessions from UniProt …")
        new = fetch_pfam_domains_batch(missing, batch_size=batch_size)
        cache.update(new)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
        if verbose:
            print(f"  Cache now contains {len(cache):,} entries (saved to {cache_path})")
    elif verbose:
        print(f"  All {len(requested):,} requested accessions already cached.")

    return {a: cache[a] for a in requested if a in cache}


def fetch_pfam_counts_batch(accessions, batch_size=100):
    """Backwards-compatible wrapper: returns ``{accession: n_pfam_domains}``.

    Now backed by the persistent cache via :func:`load_or_fetch_pfam_domains`.
    """
    acc2pfam = load_or_fetch_pfam_domains(accessions, batch_size=batch_size)
    return {a: len(s) for a, s in acc2pfam.items()}


def fetch_cath_domains_batch(accessions, batch_size=100):
    """Query UniProt REST API for the *set of CATH/Gene3D superfamily IDs* per protein.

    Returns ``{accession: set(cath_ids)}``. Accessions that the API returns
    with no Gene3D cross-references are stored as empty sets (so we can tell
    "no folds" apart from "not yet fetched").
    """
    base = "https://rest.uniprot.org/uniprotkb/search"
    acc2cath = {}

    n_batches = (len(accessions) + batch_size - 1) // batch_size
    for i in range(0, len(accessions), batch_size):
        batch = accessions[i:i+batch_size]
        query = " OR ".join(f"accession:{a}" for a in batch)
        params = {
            "query": query,
            "fields": "accession,xref_gene3d",
            "format": "json",
            "size": str(len(batch)),
        }

        for attempt in range(3):
            try:
                resp = requests.get(base, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                for entry in data.get("results", []):
                    acc = entry["primaryAccession"]
                    cath_ids = set()
                    for xref in entry.get("uniProtKBCrossReferences", []):
                        if xref.get("database") == "Gene3D":
                            cath_ids.add(xref.get("id", ""))
                    acc2cath[acc] = cath_ids
                # Mark accessions UniProt didn't return at all as empty too.
                for a in batch:
                    acc2cath.setdefault(a, set())
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  ⚠ Failed batch {i//batch_size}: {e}")

        if (i // batch_size) % 20 == 0:
            print(f"  batch {i//batch_size + 1}/{n_batches}  "
                  f"({len(acc2cath):,} fetched)")
        time.sleep(0.15)

    return acc2cath


def load_or_fetch_cath_domains(accessions, cache_path=None, batch_size=100,
                                verbose=True):
    """Persistent on-disk cache for UniProt → CATH/Gene3D superfamily sets.

    Parallels :func:`load_or_fetch_pfam_domains`. Loads existing annotations
    from ``cache_path`` (a pickle mapping ``accession -> set(cath_ids)``),
    fetches only the missing accessions from UniProt, and writes the merged
    dictionary back to disk.
    """
    if cache_path is None:
        primary_dir = os.path.dirname(CATH_CACHE_PATH_PRIMARY)
        cache_path = (CATH_CACHE_PATH_PRIMARY
                      if os.path.isdir(primary_dir)
                      else CATH_CACHE_PATH_FALLBACK)

    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
            if verbose:
                print(f"  Loaded {len(cache):,} cached CATH annotations"
                      f" from {cache_path}")
        except Exception as e:
            print(f"  ⚠ Could not read CATH cache ({e}); starting fresh.")

    requested = list(dict.fromkeys(accessions))
    missing = [a for a in requested if a not in cache]

    if missing:
        if verbose:
            print(f"  Fetching {len(missing):,} missing accessions from UniProt …")
        new = fetch_cath_domains_batch(missing, batch_size=batch_size)
        cache.update(new)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
        if verbose:
            print(f"  Cache now contains {len(cache):,} entries (saved to {cache_path})")
    elif verbose:
        print(f"  All {len(requested):,} requested accessions already cached.")

    return {a: cache[a] for a in requested if a in cache}

# ═══════════════════════════════════════════════════════════════════════════════
# GO Biological Process helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _fetch_go_bp_single_batch(batch, evidence_codes):
    """Fetch one batch; raises on HTTP error so caller can split on 400."""
    base = "https://rest.uniprot.org/uniprotkb/search"
    query = " OR ".join(f"accession:{a}" for a in batch)
    params = {
        "query": query,
        "fields": "accession,go_p",
        "format": "json",
        "size": str(len(batch)),
    }
    resp = requests.get(base, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    out = {}
    for entry in data.get("results", []):
        acc = entry["primaryAccession"]
        bp = set()
        for xref in entry.get("uniProtKBCrossReferences", []):
            if xref.get("database") != "GO":
                continue
            aspect = None
            ev = None
            for prop in xref.get("properties", []):
                if prop.get("key") == "GoTerm":
                    # "P:apoptotic process" -> aspect = "P"
                    aspect = prop.get("value", "")[:1]
                elif prop.get("key") == "GoEvidenceType":
                    # "IEA:UniProtKB-KW" -> code = "IEA"
                    ev = prop.get("value", "").split(":", 1)[0]
            if aspect == "P" and ev in evidence_codes:
                bp.add(xref.get("id", ""))
        bp.discard("")
        out[acc] = bp
    # Accessions not returned at all -> empty set
    for a in batch:
        out.setdefault(a, set())
    return out


def fetch_go_bp_batch(accessions, batch_size=50,
                      evidence_codes=GO_TRUSTED_EVIDENCE):
    """Query UniProt REST for GO Biological Process terms per protein.

    Only BP-aspect GO terms whose evidence code is in ``evidence_codes`` are
    kept. Returns ``{accession: set(go_ids)}``. Unannotated / missing
    accessions are stored as empty sets so "no trusted BP terms" can be
    distinguished from "not fetched".

    Handles UniProt's URL-length 400 errors by recursively halving the batch
    on failure, down to single-accession requests.
    """
    acc2go = {}
    n_batches = (len(accessions) + batch_size - 1) // batch_size

    def _run(batch, depth=0):
        for attempt in range(3):
            try:
                acc2go.update(_fetch_go_bp_single_batch(batch, evidence_codes))
                return
            except requests.exceptions.HTTPError as e:
                status = getattr(e.response, "status_code", None)
                if status == 400 and len(batch) > 1:
                    # URL too long / query rejected -> split
                    mid = len(batch) // 2
                    _run(batch[:mid], depth + 1)
                    _run(batch[mid:], depth + 1)
                    return
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  Failed sub-batch (size {len(batch)}): {e}")
                    for a in batch:
                        acc2go.setdefault(a, set())
                    return
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  Failed sub-batch (size {len(batch)}): {e}")
                    for a in batch:
                        acc2go.setdefault(a, set())
                    return

    for i in range(0, len(accessions), batch_size):
        batch = accessions[i:i + batch_size]
        _run(batch)
        if (i // batch_size) % 20 == 0:
            print(f"  batch {i//batch_size + 1}/{n_batches}  "
                  f"({len(acc2go):,} fetched)")
        time.sleep(0.15)

    return acc2go


def load_or_fetch_go_bp(accessions, cache_path=None, batch_size=50,
                        evidence_codes=GO_TRUSTED_EVIDENCE, verbose=True):
    """Persistent on-disk cache for UniProt -> GO-BP term sets.

    Mirrors :func:`load_or_fetch_pfam_domains`. BP-only, filtered by
    ``evidence_codes`` at fetch time. Changing evidence filters requires
    deleting the cache file (filter is not re-applied to cached entries).
    """
    if cache_path is None:
        primary_dir = os.path.dirname(GO_BP_CACHE_PATH_PRIMARY)
        cache_path = (GO_BP_CACHE_PATH_PRIMARY
                      if os.path.isdir(primary_dir)
                      else GO_BP_CACHE_PATH_FALLBACK)

    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
            if verbose:
                print(f"  Loaded {len(cache):,} cached GO-BP annotations"
                      f" from {cache_path}")
        except Exception as e:
            print(f"  Could not read GO-BP cache ({e}); starting fresh.")

    requested = list(dict.fromkeys(accessions))
    missing = [a for a in requested if a not in cache]

    if missing:
        if verbose:
            print(f"  Fetching {len(missing):,} missing accessions from UniProt ...")
        new = fetch_go_bp_batch(missing, batch_size=batch_size,
                                evidence_codes=evidence_codes)
        cache.update(new)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
        if verbose:
            print(f"  Cache now contains {len(cache):,} entries "
                  f"(saved to {cache_path})")
    elif verbose:
        print(f"  All {len(requested):,} requested accessions already cached.")

    return {a: cache[a] for a in requested if a in cache}


def download_go_obo(cache_path=GO_OBO_CACHE_PATH, url=GO_OBO_URL, force=False):
    """Download the go-basic.obo ontology (idempotent; ~40 MB)."""
    if os.path.exists(cache_path) and not force:
        return cache_path
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(f"  Downloading GO OBO from {url} ...")
    r = requests.get(url, timeout=180, stream=True)
    r.raise_for_status()
    with open(cache_path, "wb") as fh:
        for chunk in r.iter_content(1024 * 64):
            fh.write(chunk)
    print(f"  Saved to {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)")
    return cache_path


# ═══════════════════════════════════════════════════════════════════════════════
# kNN cache (per-PLM, per-k Euclidean kNN; self removed)
# ═══════════════════════════════════════════════════════════════════════════════

def load_or_build_nn_cache(plm, accs_p, X_p, k_probe, cache_dir=None,
                           force=False, verbose=True):
    """Compute or load top-``k_probe`` Euclidean kNN of every row of ``X_p``.

    Cache layout: one compressed ``.npz`` per (plm, k_probe) under
    ``cache_dir``, with three arrays:

    - ``d``    : (N, k_probe) float32 distances, self removed (col 0 = NN1)
    - ``idx``  : (N, k_probe) int32 indices into ``accs_p``
    - ``accs`` : (N,) accession order at cache time (staleness check)

    If the cached k is at least ``k_probe`` and accessions match, the result
    is sliced; otherwise the cache is rebuilt.

    Parameters
    ----------
    plm : str
        Embedding-space name; used as the cache filename stem.
    accs_p : 1-D ndarray of str
        Accessions in the same order as rows of ``X_p``.
    X_p : ndarray (N, D)
        Embedding matrix.
    k_probe : int
        Number of neighbours to return (self excluded).
    cache_dir : str or None
        Override directory. ``None`` -> ``NN_CACHE_DIR_PRIMARY`` when the pool
        drive is mounted, else ``NN_CACHE_DIR_FALLBACK``.
    force : bool
        Recompute even if a usable cache exists.
    """
    from sklearn.neighbors import NearestNeighbors  # local import: heavy dep

    path, candidates = _cache_candidates(f"{plm}_k{k_probe}.npz", NN_CACHE_DIR_PRIMARY,
                                         NN_CACHE_DIR_FALLBACK, cache_dir)
    for cand in ([] if force else candidates):
        if not cand.exists():
            continue
        try:
            with np.load(cand, allow_pickle=False) as z:
                cached_accs = z["accs"]
                cached_d    = z["d"]
                cached_idx  = z["idx"]
            accs_match = (cached_accs.shape == np.asarray(accs_p).shape
                          and (cached_accs == np.asarray(accs_p)).all())
            if accs_match and cached_d.shape[1] >= k_probe:
                if verbose:
                    print(f"  {plm}: loaded kNN cache from {cand}  "
                          f"(N={cached_d.shape[0]:,}, cached k={cached_d.shape[1]})")
                return {
                    "d":   cached_d[:, :k_probe].copy(),
                    "idx": cached_idx[:, :k_probe].copy(),
                }
            if verbose:
                reason = ("accessions changed" if not accs_match
                          else f"cached k={cached_d.shape[1]} < requested {k_probe}")
                print(f"  {plm}: cache unusable at {cand} ({reason})")
        except Exception as e:
            if verbose:
                print(f"  {plm}: cache read failed at {cand} ({e})")

    if verbose:
        if not force and not any(c.exists() for c in candidates):
            print(f"  {plm}: no cache found in "
                  + " or ".join(str(c.parent) for c in candidates))
        print(f"  {plm}: computing kNN (k={k_probe}, pool={X_p.shape[0]:,}, "
              f"dim={X_p.shape[1]}) ...")
    nn = NearestNeighbors(
        n_neighbors=min(k_probe + 1, X_p.shape[0]),
        metric="euclidean", algorithm="brute", n_jobs=-1,
    )
    nn.fit(X_p)
    d_all, idx_all = nn.kneighbors(X_p)
    d_neigh   = d_all[:, 1:].astype(np.float32)
    idx_neigh = idx_all[:, 1:].astype(np.int32)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d=d_neigh, idx=idx_neigh,
                        accs=np.asarray(accs_p))
    if verbose:
        size_mb = path.stat().st_size / 1024**2
        print(f"  {plm}: saved kNN cache to {path}  ({size_mb:.1f} MB)")
    return {"d": d_neigh, "idx": idx_neigh}


# ═══════════════════════════════════════════════════════════════════════════════
# Generic pickle cache with signature-based invalidation
# ═══════════════════════════════════════════════════════════════════════════════

GENERIC_CACHE_DIR_PRIMARY  = str(DATA_ROOT / "v2_cache")
GENERIC_CACHE_DIR_FALLBACK = str(Path(__file__).parent / ".cache" / "v2_cache")


def _generic_cache_dir(cache_dir=None):
    if cache_dir is not None:
        return Path(cache_dir)
    primary_parent = os.path.dirname(GENERIC_CACHE_DIR_PRIMARY)
    return Path(GENERIC_CACHE_DIR_PRIMARY) if os.path.isdir(primary_parent) \
                                            else Path(GENERIC_CACHE_DIR_FALLBACK)


def load_or_build_pickle(name, signature, builder, cache_dir=None, verbose=True):
    """Generic pickle cache. The cache file stores ``(signature, payload)``.

    ``builder()`` is called only when the cache is missing, unreadable, or the
    stored signature doesn't match ``signature`` (deep equality). The signature
    is anything ``pickle`` can serialise -- typically a small dict of
    hyperparameters + a hash / tuple of input identifiers (e.g. accession
    order) that determines whether the cached result is still valid.

    Parameters
    ----------
    name : str
        Filename stem (without extension); ``.pkl`` is appended.
    signature : Any
        Lightweight, hashable-by-equality descriptor of inputs / hyperparams.
    builder : Callable[[], Any]
        Zero-arg callable that produces the payload when the cache is invalid.
    cache_dir : str or None
        Override directory. None -> pool-primary or local fallback.
    """
    path, candidates = _cache_candidates(f"{name}.pkl", GENERIC_CACHE_DIR_PRIMARY,
                                         GENERIC_CACHE_DIR_FALLBACK, cache_dir)
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            with open(cand, "rb") as fh:
                cached_sig, payload = pickle.load(fh)
            if cached_sig == signature:
                if verbose:
                    print(f"  Loaded cache: {cand}")
                return payload
            if verbose:
                print(f"  Cache signature mismatch: {cand}; rebuilding.")
        except Exception as e:
            if verbose:
                print(f"  Cache read failed ({e}): {cand}; rebuilding.")
    if verbose and not any(c.exists() for c in candidates):
        print(f"  No cache found: " + " or ".join(str(c) for c in candidates))

    payload = builder()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump((signature, payload), fh)
    if verbose:
        size_mb = path.stat().st_size / 1024**2
        print(f"  Saved cache: {path}  ({size_mb:.1f} MB)")
    return payload


# ═══════════════════════════════════════════════════════════════════════════════
# Pfam family names (InterPro REST API)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_pfam_descriptions(pfam_ids, sleep=0.1):
    """Fetch Pfam family names via the InterPro REST API. One request per ID.

    The ``?format=json`` query parameter is required for entries that have been
    integrated into an InterPro accession (most well-known families); without
    it the server content-negotiates to HTML and returns 404 for the JSON path.
    """
    url_tmpl = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{pf}/?format=json"
    names = {}
    for pf in pfam_ids:
        for attempt in range(3):
            try:
                r = requests.get(url_tmpl.format(pf=pf), timeout=15)
                if r.status_code == 404:
                    names[pf] = ""
                    break
                r.raise_for_status()
                meta = r.json().get("metadata", {})
                nm = meta.get("name", {})
                if isinstance(nm, dict):
                    names[pf] = nm.get("name") or nm.get("short") or ""
                else:
                    names[pf] = str(nm) if nm else ""
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  failed to fetch {pf}: {e}")
                    names[pf] = ""
        time.sleep(sleep)
    return names


def load_or_fetch_pfam_descriptions(pfam_ids, cache_path=None, verbose=True):
    """Persistent cache for Pfam family names. Same pool-primary / .cache fallback
    pattern as the annotation caches."""
    if cache_path is None:
        primary_dir = os.path.dirname(PFAM_NAMES_CACHE_PATH_PRIMARY)
        cache_path = (PFAM_NAMES_CACHE_PATH_PRIMARY
                      if os.path.isdir(primary_dir)
                      else PFAM_NAMES_CACHE_PATH_FALLBACK)

    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
            if verbose:
                print(f"  Loaded {len(cache):,} cached Pfam descriptions"
                      f" from {cache_path}")
        except Exception as e:
            print(f"  Could not read Pfam-names cache ({e}); starting fresh.")

    requested = list(dict.fromkeys(pfam_ids))
    # Treat empty strings as "missing" too, so a previous failed/404 fetch can
    # be retried (e.g. after the API endpoint quirk was fixed).
    missing = [p for p in requested if not cache.get(p)]

    if missing:
        if verbose:
            print(f"  Fetching {len(missing):,} Pfam descriptions from InterPro ...")
        new = fetch_pfam_descriptions(missing)
        cache.update(new)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
        if verbose:
            print(f"  Cache now contains {len(cache):,} entries (saved to {cache_path})")
    elif verbose:
        print(f"  All {len(requested):,} requested Pfam descriptions cached.")

    return {p: cache.get(p, "") for p in requested}


# ═════════════════════════════════════════════════════════════════════════════
# Ensembl Compara orthology on a UniProt-accession pool
# ═════════════════════════════════════════════════════════════════════════════
# The BioMart tables (UniProt <-> Ensembl gene xrefs, and Compara orthologs between every
# pair of the six species) are downloaded and cached by scripts/check_ensembl_orthology.py;
# this only reads that cache.
ENSEMBL_COMPARA_DIR_PRIMARY  = str(DATA_ROOT / "inputs/ensembl_compara")
ENSEMBL_COMPARA_DIR_FALLBACK = str(Path(__file__).parent / ".cache" / "ensembl_compara")
ENSEMBL_SHORT = {"human": "hsapiens", "chimpanzee": "ptroglodytes", "bonobo": "ppaniscus",
                 "gorilla": "ggorilla", "orangutan": "pabelii", "gibbon": "nleucogenys"}


def load_ensembl_ortholog_pairs(accs, species_of, cache_dir=None):
    """Cross-species Ensembl Compara ortholog pairs among the accessions of a pool.

    Parameters
    ----------
    accs : iterable of str
        Pool accessions (UniProt).
    species_of : dict
        accession -> species key (keys of ``ENSEMBL_SHORT``).
    cache_dir : str or None
        Directory with the cached BioMart TSVs; defaults to the pool drive, else ``.cache``.

    Returns
    -------
    pairs : DataFrame
        One row per unordered accession pair: ``acc_a``, ``acc_b``, ``sp_a``, ``sp_b``,
        ``orthology_type`` (``ortholog_one2one`` / ``_one2many`` / ``_many2many``).
    acc2gene : dict
        accession -> set of Ensembl gene ids (pool accessions with an xref only).
    """
    d = Path(cache_dir or (ENSEMBL_COMPARA_DIR_PRIMARY if os.path.isdir(ENSEMBL_COMPARA_DIR_PRIMARY)
                           else ENSEMBL_COMPARA_DIR_FALLBACK))
    if not (d / "ortho_hsapiens_ptroglodytes.tsv").exists():
        raise FileNotFoundError(f"no Ensembl Compara cache in {d}; "
                                "run scripts/check_ensembl_orthology.py first")
    pool = set(accs)
    acc2gene, gene2acc = {}, {}
    for sp, short in ENSEMBL_SHORT.items():
        for col in ("uniprotswissprot", "uniprotsptrembl"):
            x = pd.read_csv(d / f"xref_{short}_{col}.tsv", sep="\t", dtype=str).dropna()
            for g, a in zip(x["ensembl_gene_id"], x[col]):
                if a in pool and species_of.get(a) == sp:
                    acc2gene.setdefault(a, set()).add(g)
                    gene2acc.setdefault(g, set()).add(a)
    rows = {}
    species = list(ENSEMBL_SHORT)
    for i, sp_a in enumerate(species):
        for sp_b in species[i + 1:]:
            a, b = ENSEMBL_SHORT[sp_a], ENSEMBL_SHORT[sp_b]
            h = pd.read_csv(d / f"ortho_{a}_{b}.tsv", sep="\t", dtype=str).dropna()
            for ga, gb, t in h.itertuples(index=False):
                for xa in gene2acc.get(ga, ()):
                    for xb in gene2acc.get(gb, ()):
                        rows[(xa, xb)] = (sp_a, sp_b, t)
    pairs = pd.DataFrame([(xa, xb, sa, sb, t) for (xa, xb), (sa, sb, t) in rows.items()],
                         columns=["acc_a", "acc_b", "sp_a", "sp_b", "orthology_type"])
    return pairs, acc2gene


# ───────────────────────────────────────────────────────────────────────────────
# UniRef50 cluster sizes (family-depth proxy, supplementary analyses)
# ───────────────────────────────────────────────────────────────────────────────
UNIREF50_SIZE_CSV      = str(DATA_ROOT / "inputs" / "uniref50_cluster_size.csv")
UNIREF50_SIZE_FALLBACK = str(Path(__file__).parent / ".cache" / "uniref50_cluster_size.pkl")


def load_uniref50_sizes():
    """accession -> UniRef50 cluster size (int) for the pool proteins.

    Reads ``inputs/uniref50_cluster_size.csv`` from the data root (figshare deposit); falls
    back to the legacy pickle under ``.cache/`` if present.
    """
    if os.path.exists(UNIREF50_SIZE_CSV):
        t = pd.read_csv(UNIREF50_SIZE_CSV)
        return dict(zip(t["accession"], t["uniref50_cluster_size"].astype(int)))
    if os.path.exists(UNIREF50_SIZE_FALLBACK):
        with open(UNIREF50_SIZE_FALLBACK, "rb") as fh:
            return pickle.load(fh)
    raise FileNotFoundError(f"{UNIREF50_SIZE_CSV} missing -- download uniref50_cluster_size.csv "
                            "from the figshare deposit into <data root>/inputs/")
