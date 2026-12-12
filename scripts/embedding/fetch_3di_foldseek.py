#!/usr/bin/env python3
"""
fetch_3di_foldseek.py
=====================
Local pipeline to:
  1. Parse UniProt FASTA files → extract accessions
  2. Download AlphaFold predicted structures (PDB) per accession
  3. Run Foldseek createdb → extract 3Di structure-alphabet sequences
  4. Output one lowercase 3Di FASTA per species (ready for ProstT5 <fold2AA>)

Requirements:
  - Python ≥ 3.9
  - requests (pip install requests)
  - foldseek binary on PATH (conda install -c conda-forge -c bioconda foldseek)

Usage:
  python fetch_3di_foldseek.py \
      --fasta-dir  Data/ape_proteomes \
      --human-fasta Data/human_proteome.fasta \
      --out-dir    Data/3di_fasta \
      --pdb-dir    Data/alphafold_pdbs \
      --workers 16
"""

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# ── constants ────────────────────────────────────────────────────────────────
AF_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"
CHUNK = 64 * 1024  # 64 KB download chunks
SESSION = None  # set up in main()

# Cache for AlphaFold PDB URLs (populated via API)
AF_URL_CACHE: dict[str, str] = {}

log = logging.getLogger("fetch_3di")


# ── FASTA parsing ────────────────────────────────────────────────────────────
def parse_accessions(fasta_path: Path) -> list[str]:
    """Return list of UniProt accessions from FASTA headers.

    Handles both formats:
        >sp|Q66K14|TBC9B_HUMAN ...
        >tr|A0A2I2Y1S1|A0A2I2Y1S1_GORGO ...
    """
    accessions = []
    with open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                parts = line.split("|")
                if len(parts) >= 2:
                    accessions.append(parts[1].strip())
    log.info(f"  {fasta_path.name}: {len(accessions):,} accessions")
    return accessions


# ── AlphaFold download ───────────────────────────────────────────────────────
def get_alphafold_pdb_url(acc: str) -> str | None:
    """Get the PDB URL for an accession from AlphaFold API."""
    if acc in AF_URL_CACHE:
        return AF_URL_CACHE[acc]
    
    url = AF_API_URL.format(acc=acc)
    try:
        r = SESSION.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            if data and len(data) > 0:
                pdb_url = data[0].get("pdbUrl", "")
                AF_URL_CACHE[acc] = pdb_url
                return pdb_url
    except Exception:
        pass
    return None


def download_one(acc: str, out_dir: Path) -> tuple[str, bool, str]:
    """Download a single AlphaFold PDB.  Returns (acc, success, message)."""
    # Check for any existing file matching this accession
    existing = list(out_dir.glob(f"AF-{acc}-F1-model_v*.pdb"))
    if existing and existing[0].stat().st_size > 0:
        return acc, True, "cached"

    # Get URL from API (handles version dynamically)
    url = get_alphafold_pdb_url(acc)
    if not url:
        return acc, False, "not in AlphaFold DB"
    
    # Extract filename from URL
    filename = url.split("/")[-1]
    out_path = out_dir / filename
    
    try:
        r = SESSION.get(url, timeout=30)
        if r.status_code == 200:
            out_path.write_bytes(r.content)
            return acc, True, "downloaded"
        else:
            return acc, False, f"HTTP {r.status_code}"
    except Exception as e:
        return acc, False, str(e)


def download_species(
    species: str,
    accessions: list[str],
    pdb_root: Path,
    workers: int,
) -> tuple[int, int]:
    """Download AlphaFold PDBs for one species. Returns (ok, fail) counts."""
    sp_dir = pdb_root / species
    sp_dir.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    total = len(accessions)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one, acc, sp_dir): acc for acc in accessions
        }
        for i, fut in enumerate(as_completed(futures), 1):
            acc, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
                log.debug(f"    FAIL {acc}: {msg}")
            if i % 2000 == 0 or i == total:
                log.info(
                    f"    [{species}] {i:,}/{total:,}  "
                    f"(ok={ok:,}, fail={fail:,})"
                )

    log.info(
        f"  {species}: {ok:,} downloaded/cached, {fail:,} missing "
        f"({fail / total * 100:.1f}% missing)"
    )
    return ok, fail


# ── Foldseek 3Di extraction ─────────────────────────────────────────────────
def run_foldseek(species: str, pdb_dir: Path, out_fasta: Path) -> bool:
    """Run foldseek createdb + convert2fasta to get 3Di sequences.

    Workflow:
        foldseek createdb <pdb_dir> <db>
        foldseek lndb <db_h> <db_ss_h>     # link headers so convert2fasta works
        foldseek convert2fasta <db_ss> <out.fasta>
    """
    if not any(pdb_dir.glob("*.pdb")):
        log.warning(f"  {species}: no PDB files found, skipping Foldseek")
        return False

    with tempfile.TemporaryDirectory(prefix=f"foldseek_{species}_") as tmpdir:
        db_prefix = os.path.join(tmpdir, f"{species}_db")
        tmp_work = os.path.join(tmpdir, "tmp")

        # Step 1: createdb
        log.info(f"  [{species}] foldseek createdb ...")
        cmd_create = [
            "foldseek", "createdb",
            str(pdb_dir),
            db_prefix,
            "--threads", "4",
        ]
        res = subprocess.run(cmd_create, capture_output=True, text=True)
        if res.returncode != 0:
            log.error(f"  foldseek createdb failed:\n{res.stderr}")
            return False

        # Step 2: link headers so _ss gets the PDB file names as headers
        db_h = db_prefix + "_h"
        db_ss_h = db_prefix + "_ss_h"
        log.info(f"  [{species}] foldseek lndb (link headers) ...")
        cmd_lndb = ["foldseek", "lndb", db_h, db_ss_h]
        res = subprocess.run(cmd_lndb, capture_output=True, text=True)
        if res.returncode != 0:
            log.error(f"  foldseek lndb failed:\n{res.stderr}")
            return False

        # Also link the .dbtype file
        db_h_dbtype = db_h + ".dbtype"
        db_ss_h_dbtype = db_ss_h + ".dbtype"
        if os.path.exists(db_h_dbtype) and not os.path.exists(db_ss_h_dbtype):
            shutil.copy2(db_h_dbtype, db_ss_h_dbtype)

        # Step 3: convert2fasta on _ss (structure alphabet) database
        db_ss = db_prefix + "_ss"
        raw_fasta = os.path.join(tmpdir, f"{species}_3di_raw.fasta")
        log.info(f"  [{species}] foldseek convert2fasta ...")
        cmd_conv = ["foldseek", "convert2fasta", db_ss, raw_fasta]
        res = subprocess.run(cmd_conv, capture_output=True, text=True)
        if res.returncode != 0:
            log.error(f"  foldseek convert2fasta failed:\n{res.stderr}")
            return False

        # Step 4: post-process – lowercase + clean accession headers
        n_seqs = _postprocess_3di(raw_fasta, out_fasta)
        log.info(f"  [{species}] wrote {n_seqs:,} 3Di sequences → {out_fasta}")

    return True


def _postprocess_3di(raw_path: str, out_path: Path) -> int:
    """Convert Foldseek 3Di FASTA to lowercase with clean UniProt headers.

    Foldseek headers look like:  >AF-Q66K14-F1-model_v4.pdb
    We convert to:               >Q66K14
    And lowercase the 3Di sequence for ProstT5 <fold2AA> format.
    """
    # regex to extract accession from AF filename
    acc_re = re.compile(r"AF-([A-Za-z0-9]+)-F\d+-model")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(raw_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                m = acc_re.search(line)
                if m:
                    fout.write(f">{m.group(1)}\n")
                else:
                    # fallback: keep original header
                    fout.write(line)
                n += 1
            else:
                # lowercase 3Di tokens for ProstT5
                fout.write(line.strip().lower() + "\n")
    return n


# ── main ─────────────────────────────────────────────────────────────────────
def build_species_map(
    fasta_dir: Path, human_fasta: Path | None
) -> dict[str, Path]:
    """Map species name → FASTA path."""
    species_map: dict[str, Path] = {}
    if human_fasta and human_fasta.exists():
        species_map["human"] = human_fasta
    if fasta_dir and fasta_dir.is_dir():
        for f in sorted(fasta_dir.glob("*.fasta")):
            name = f.stem  # e.g. gorilla, pan_paniscus
            species_map[name] = f
    return species_map


def check_foldseek():
    """Verify foldseek is on PATH."""
    if shutil.which("foldseek") is None:
        log.error(
            "foldseek not found on PATH.\n"
            "Install with:  conda install -c conda-forge -c bioconda foldseek\n"
            "Or download:   https://github.com/steineggerlab/foldseek"
        )
        sys.exit(1)
    ver = subprocess.run(
        ["foldseek", "version"], capture_output=True, text=True
    )
    log.info(f"Foldseek version: {ver.stdout.strip()}")


def main():
    parser = argparse.ArgumentParser(
        description="Download AlphaFold PDBs → Foldseek 3Di FASTA (lowercase)"
    )
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        default=Path("Data/inputs/ape_proteomes"),
        help="Directory with ape FASTA files",
    )
    parser.add_argument(
        "--human-fasta",
        type=Path,
        default=Path("Data/inputs/human_proteome.fasta"),
        help="Path to human proteome FASTA",
    )
    parser.add_argument(
        "--pdb-dir",
        type=Path,
        default=Path("Data/alphafold_pdbs"),
        help="Root dir to store downloaded PDB files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("Data/inputs/3di_fasta"),
        help="Output dir for 3Di FASTA files",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel download threads (default: 16)",
    )
    parser.add_argument(
        "--species",
        nargs="*",
        default=None,
        help="Process only these species (default: all)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading, only run Foldseek on existing PDBs",
    )
    parser.add_argument(
        "--skip-foldseek",
        action="store_true",
        help="Skip Foldseek, only download PDBs",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional log file path",
    )
    args = parser.parse_args()

    # ── logging ──
    handlers = [logging.StreamHandler(sys.stdout)]
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log, mode="a"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )

    # ── setup ──
    if not args.skip_foldseek:
        check_foldseek()

    global SESSION
    SESSION = requests.Session()
    SESSION.headers.update({"User-Agent": "fetch_3di_foldseek/1.0"})
    # use connection pooling for speed
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=args.workers,
        pool_maxsize=args.workers,
        max_retries=3,
    )
    SESSION.mount("https://", adapter)

    species_map = build_species_map(args.fasta_dir, args.human_fasta)
    if args.species:
        species_map = {k: v for k, v in species_map.items() if k in args.species}

    log.info(f"Species to process: {list(species_map.keys())}")
    log.info(f"PDB dir:  {args.pdb_dir.resolve()}")
    log.info(f"Out dir:  {args.out_dir.resolve()}")

    # ── per-species pipeline ─────────────────────────────────────────────
    summary = {}
    for species, fasta_path in species_map.items():
        log.info(f"\n{'='*60}")
        log.info(f"Processing: {species}")
        log.info(f"{'='*60}")

        # 1) parse accessions
        accessions = parse_accessions(fasta_path)
        if not accessions:
            log.warning(f"  No accessions found in {fasta_path}, skipping")
            continue

        # 2) download PDBs
        pdb_sp_dir = args.pdb_dir / species
        if not args.skip_download:
            ok, fail = download_species(
                species, accessions, args.pdb_dir, args.workers
            )
            summary[species] = {"total": len(accessions), "ok": ok, "fail": fail}
        else:
            n_existing = len(list(pdb_sp_dir.glob("*.pdb"))) if pdb_sp_dir.exists() else 0
            log.info(f"  Skipping download; {n_existing:,} PDBs already present")
            summary[species] = {
                "total": len(accessions),
                "ok": n_existing,
                "fail": len(accessions) - n_existing,
            }

        # 3) run Foldseek → 3Di FASTA
        if not args.skip_foldseek:
            out_fasta = args.out_dir / f"{species}_3di.fasta"
            run_foldseek(species, pdb_sp_dir, out_fasta)

    # ── summary ──────────────────────────────────────────────────────────
    log.info(f"\n{'='*60}")
    log.info("SUMMARY")
    log.info(f"{'='*60}")
    total_ok = total_fail = 0
    for sp, s in summary.items():
        log.info(
            f"  {sp:25s}  total={s['total']:>6,}  "
            f"ok={s['ok']:>6,}  fail={s['fail']:>6,}  "
            f"({s['fail']/s['total']*100:.1f}% missing)"
        )
        total_ok += s["ok"]
        total_fail += s["fail"]
    log.info(f"  {'TOTAL':25s}  ok={total_ok:>6,}  fail={total_fail:>6,}")

    if not args.skip_foldseek:
        log.info(f"\n3Di FASTA files written to: {args.out_dir.resolve()}")
        log.info("These files are ready for ProstT5 with <fold2AA> prefix.")


if __name__ == "__main__":
    main()
