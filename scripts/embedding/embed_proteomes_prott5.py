#!/usr/bin/env python3
"""
Embed human + ape proteomes with ProtT5-XL-U50 (mean pooling).

Outputs a single HDF5 file where every protein has:
  - 1024-dim ProtT5 embedding
  - species label
  - UniProt accession & entry name

Usage (local / MPS — half precision):
    python scripts/embed_proteomes_prott5.py

Usage (server / CUDA — full precision, larger batches):
    python embed_proteomes_prott5.py \
        --fasta-dir ~/ape_proteomes \
        --human-fasta ~/human_proteome.fasta \
        --output ~/proteome_embeddings_prott5.h5 \
        --precision fp32 \
        --max-tokens 8000 \
        --max-seq-len 2000

Intermediate layers (--layers): one forward pass, one dataset per requested layer.
    --layers 25% 50% 75% 100%   -> embeddings_d25, embeddings_d50, embeddings_d75, embeddings
    --layers 8 16               -> embeddings_layer08, embeddings_layer16
Depths round to the nearest transformer block; each dataset records its block,
n_layers and depth_pct as attributes. The last block is always written as
"embeddings" (final layer-normed output, identical to the single-layer runs).
Default: 100% only.
"""

import os, re, time, sys, argparse, logging
import numpy as np
import h5py
import torch
from transformers import T5Tokenizer, T5EncoderModel

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("embed_proteomes_prott5.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


DATA_ROOT = os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data")


def parse_args():
    p = argparse.ArgumentParser(description="ProtT5 proteome embedding pipeline")
    p.add_argument("--fasta-dir", default=f"{DATA_ROOT}/inputs/ape_proteomes",
                   help="Directory with ape proteome FASTA files")
    p.add_argument("--human-fasta", default=f"{DATA_ROOT}/inputs/human_proteome.fasta",
                   help="Path to human proteome FASTA")
    p.add_argument("--output", default=f"{DATA_ROOT}/embeddings/proteome_embeddings_prott5.h5",
                   help="Output HDF5 path")
    p.add_argument("--precision", choices=["fp16", "fp32"], default=None,
                   help="Model precision (default: fp32 on CUDA, fp16 on MPS/CPU)")
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="Truncate sequences longer than this (default: 2000 on CUDA, 1000 on MPS)")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="Max total tokens per batch (default: 8000 on CUDA, 4000 on MPS)")
    p.add_argument("--device", default=None,
                   help="Device: cuda, mps, or cpu (auto-detected if omitted)")
    p.add_argument("--model-path", default="Rostlab/prot_t5_xl_uniref50",
                   help="Local path or HF model ID for ProtT5 (default: Rostlab/prot_t5_xl_uniref50)")
    p.add_argument("--skip-human", action="store_true",
                   help="Skip human proteome (process apes only)")
    p.add_argument("--accessions", default=None,
                   help="Text file with one UniProt accession per line: embed only these "
                        "proteins (e.g. the CKA pool). Default: every protein")
    p.add_argument("--layers", nargs="+", default=["100%"],
                   help="Layers to save: depths as a share of the transformer blocks "
                        "(e.g. 25%% 50%% 75%% 100%%) and/or block indices (e.g. 8 16; "
                        "0 = token embeddings). "
                        "Default: 100%% (last layer only, stored as 'embeddings')")
    p.add_argument("--max-block", type=int, default=None,
                   help="Early-layer runs: load only the first max-block + 1 "
                        "transformer blocks; every --layers entry must be <= "
                        "max-block, and those blocks equal the full model's. "
                        "Default: full model")
    return p.parse_args()


def get_device(requested):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── FASTA reader ─────────────────────────────────────────────────────────────
def read_fasta(path):
    """Read FASTA → list of (accession, entry_name, sequence)."""
    logger.info(f"Reading FASTA file: {path}")
    records = []
    header, seq_parts = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((*header, "".join(seq_parts)))
                parts = line[1:].split("|")
                acc = parts[1] if len(parts) >= 3 else parts[0].split()[0]
                entry = parts[2].split()[0] if len(parts) >= 3 else parts[0].split()[0]
                header = (acc, entry)
                seq_parts = []
            else:
                seq_parts.append(line)
    if header:
        records.append((*header, "".join(seq_parts)))
    seq_lens = [len(r[2]) for r in records]
    logger.info(f"  ✔ FASTA loaded: {len(records)} proteins, "
                f"seq lengths: min={min(seq_lens)}, max={max(seq_lens)}, "
                f"mean={np.mean(seq_lens):.0f}")
    return records


# ── Layer selection ──────────────────────────────────────────────────────────
def parse_layer_specs(specs, n_layers):
    """--layers tokens -> sorted [(block, dataset_name)].

    "25%" = depth as a share of the n_layers transformer blocks, rounded to the
    nearest block (half up); a bare integer = that block (0..n_layers). Block k is
    the output of the k-th transformer block (0 = the token embeddings, before any
    block). The last block is stored as
    "embeddings" (the final, layer-normed output, exactly as before); the others
    as "embeddings_d25" (depth given) or "embeddings_layer08" (block given), and
    carry the model's raw residual stream (the final layer norm only applies to
    the last block)."""
    out = {}
    for s in specs:
        s = str(s).strip()
        if s.endswith("%"):
            pct = float(s[:-1])
            if not 0 < pct <= 100:
                raise ValueError(f"--layers {s}: depth must be in (0, 100]%")
            k = max(1, int(pct / 100 * n_layers + 0.5))
            name = f"embeddings_d{pct:g}"
        else:
            k = int(s)
            if not 0 <= k <= n_layers:
                raise ValueError(f"--layers {s}: block must be in 0..{n_layers}")
            name = f"embeddings_layer{k:02d}"
        out.setdefault(k, "embeddings" if k == n_layers else name)
    return sorted(out.items())


def write_layer_datasets(grp, embs, layers, n_layers):
    """One gzip dataset per requested layer, tagged with its block and depth."""
    for k, name in layers:
        ds = grp.create_dataset(name, data=embs[name], compression="gzip",
                                compression_opts=4)
        ds.attrs["block"] = k
        ds.attrs["n_layers"] = n_layers
        ds.attrs["depth_pct"] = 100.0 * k / n_layers


def truncate_blocks(owner, attr, max_block, layers, n_layers):
    """Early-layer runs: keep only transformer blocks 1..max_block + 1 of `owner.<attr>`.

    hidden_states[k] for k <= max_block are then exactly the full model's: the one extra
    block keeps the final layer norm, which only touches the last entry, off them."""
    if not 0 <= max_block < n_layers - 1:
        raise SystemExit(f"--max-block {max_block}: must be in 0..{n_layers - 2}")
    if any(k > max_block for k, _ in layers):
        raise SystemExit(f"--max-block {max_block}: --layers asks for a deeper block")
    setattr(owner, attr, getattr(owner, attr)[:max_block + 1])
    print(f"  Truncated to blocks 1..{max_block + 1} of {n_layers} (early-layer run)")


# ── Embedding function ───────────────────────────────────────────────────────
@torch.no_grad()
def embed_sequences(sequences, tokenizer, model, device, max_len=1000,
                    max_tokens=4000, layers=None, n_layers=None):
    """
    Embed protein sequences with ProtT5 (mean pooling over residue embeddings).
    Uses length-sorted adaptive batching to avoid MPS OOM.
    Returns {dataset_name: (N, 1024)} in the ORIGINAL order, one entry per
    requested layer (see parse_layer_specs).
    """
    n = len(sequences)
    n_layers = n_layers or model.config.num_hidden_layers
    layers = layers or [(n_layers, "embeddings")]
    need_hidden = any(k != n_layers for k, _ in layers)
    logger.info(f"  Starting embedding of {n} sequences (max_len={max_len}, max_tokens={max_tokens})")

    # Truncate and preprocess
    processed = []
    lengths = []
    n_truncated = 0
    for seq in sequences:
        if len(seq) > max_len:
            n_truncated += 1
        seq = seq[:max_len]
        seq = re.sub(r"[UZOB]", "X", seq)
        processed.append(" ".join(list(seq)))
        lengths.append(len(seq))
    if n_truncated > 0:
        logger.warning(f"  {n_truncated} sequences truncated to {max_len} residues")

    # Sort by length for efficient batching (less wasted padding)
    sort_idx = np.argsort(lengths)
    processed_sorted = [processed[i] for i in sort_idx]
    lengths_sorted = [lengths[i] for i in sort_idx]

    embeddings_sorted = {name: [] for _, name in layers}
    i = 0
    done_count = 0
    while i < n:
        # Adaptive batch: add sequences until max_tokens exceeded
        max_len_in_batch = lengths_sorted[i]
        j = i + 1
        while j < n:
            candidate_len = max(max_len_in_batch, lengths_sorted[j])
            candidate_tokens = candidate_len * (j - i + 1)
            if candidate_tokens > max_tokens:
                break
            max_len_in_batch = candidate_len
            j += 1

        batch_strs = processed_sorted[i:j]
        ids = tokenizer(
            batch_strs, add_special_tokens=True, padding="longest",
            return_tensors="pt",
        )
        input_ids = ids["input_ids"].to(device)
        attention_mask = ids["attention_mask"].to(device)

        output = model(input_ids=input_ids, attention_mask=attention_mask,
                       output_hidden_states=need_hidden)
        mask = attention_mask.unsqueeze(-1)
        # hidden_states[k] = output of block k ([0] = token embeddings); the last
        # block comes from last_hidden_state, which carries the final layer norm.
        for k, name in layers:
            emb = output.last_hidden_state if k == n_layers else output.hidden_states[k]
            m = mask.to(emb.dtype)  # match model precision
            pooled = (emb * m).sum(dim=1) / m.sum(dim=1)
            embeddings_sorted[name].append(pooled.cpu().float().numpy())

        done_count += (j - i)
        if done_count % 500 < (j - i) or done_count == n:
            logger.info(f"    {done_count:>7d} / {n}  ({100 * done_count / n:.1f}%)"
                        f"  [batch={j-i}, padded_len={input_ids.shape[1]}]")
        i = j

    # Unsort to restore original order
    unsort_idx = np.argsort(sort_idx)
    out = {name: np.concatenate(chunks, axis=0)[unsort_idx]
           for name, chunks in embeddings_sorted.items()}
    logger.info(f"  ✔ Embedding complete: {len(out)} layer(s), output shape "
                f"{next(iter(out.values())).shape}")
    return out


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = get_device(args.device)
    is_cuda = device.type == "cuda"

    # Defaults depend on hardware
    precision = args.precision or ("fp32" if is_cuda else "fp16")
    max_seq_len = args.max_seq_len or (2000 if is_cuda else 1000)
    max_tokens = args.max_tokens or (8000 if is_cuda else 4000)
    torch_dtype = torch.float32 if precision == "fp32" else torch.float16
    keep_accs = None
    if args.accessions:
        with open(args.accessions) as fh:
            keep_accs = {line.strip() for line in fh if line.strip()}

    # Build species map from paths
    fasta_dir = args.fasta_dir
    species_map = {}
    if not args.skip_human:
        species_map[args.human_fasta] = "human"
    species_map.update({
        os.path.join(fasta_dir, "pan_troglodytes.fasta"): "chimpanzee",
        os.path.join(fasta_dir, "pan_paniscus.fasta"): "bonobo",
        os.path.join(fasta_dir, "gorilla.fasta"): "gorilla",
        os.path.join(fasta_dir, "pongo_abelii.fasta"): "orangutan",
        os.path.join(fasta_dir, "nomascus_leucogenys.fasta"): "gibbon",
    })

    logger.info("=" * 70)
    logger.info("ProtT5-XL-U50 Proteome Embedding Pipeline")
    logger.info("=" * 70)
    logger.info(f"Device:       {device}")
    logger.info(f"Precision:    {precision}")
    logger.info(f"Max seq len:  {max_seq_len}")
    logger.info(f"Max tokens:   {max_tokens}")
    logger.info(f"Output:       {args.output}")
    logger.info(f"Accessions:   {f'{len(keep_accs):,} from {args.accessions}' if keep_accs else 'all'}")
    logger.info(f"Log file:     embed_proteomes_prott5.log")

    # ── Stage 1: Load tokenizer ──────────────────────────────────────────
    model_path = args.model_path
    logger.info(f"[Stage 1/3] Loading ProtT5-XL-U50 tokenizer from: {model_path}")
    t_start = time.time()
    tokenizer = T5Tokenizer.from_pretrained(
        model_path, do_lower_case=False
    )
    logger.info(f"  ✔ Tokenizer loaded in {time.time() - t_start:.1f}s")

    # ── Stage 2: Load model ──────────────────────────────────────────────────────────────────────────
    logger.info(f"[Stage 2/3] Loading ProtT5-XL-U50 encoder ({precision}) from: {model_path}")
    t_start = time.time()
    model = T5EncoderModel.from_pretrained(
        model_path, torch_dtype=torch_dtype
    )
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"  ✔ Model loaded in {time.time() - t_start:.1f}s: {n_params:.0f}M parameters on {device}")
    n_layers = model.config.num_hidden_layers
    layers = parse_layer_specs(args.layers, n_layers)
    if args.max_block is not None:
        truncate_blocks(model.encoder, "block", args.max_block, layers, n_layers)
    logger.info("  Layers: " + ", ".join(f"{name} (block {k}/{n_layers})" for k, name in layers))

    # Process each species
    with h5py.File(args.output, "w") as h5:
        # Store run metadata
        h5.attrs["precision"] = precision
        h5.attrs["max_seq_len"] = max_seq_len
        h5.attrs["device"] = str(device)
        h5.attrs["model"] = "Rostlab/prot_t5_xl_uniref50"
        h5.attrs["n_layers"] = n_layers
        h5.attrs["layers_saved"] = [name for _, name in layers]

        logger.info("[Stage 3/3] Processing proteomes...")
        global_idx = 0
        species_count = 0
        total_species = len(species_map)
        pipeline_t0 = time.time()
        for fasta_path, species in species_map.items():
            species_count += 1
            if not os.path.exists(fasta_path):
                logger.warning(f"  ⚠ Skipping {species}: {fasta_path} not found")
                continue
            logger.info(f"─── [{species_count}/{total_species}] {species.upper()} {'─' * (45 - len(species))}")

            # Data loading
            records = read_fasta(fasta_path)
            if keep_accs is not None:
                records = [r for r in records if r[0] in keep_accs]
                logger.info(f"  {len(records)} kept (--accessions)")
                if not records:
                    continue

            accessions = [r[0] for r in records]
            entries = [r[1] for r in records]
            sequences = [r[2] for r in records]

            # Embedding calculation
            logger.info(f"  Computing embeddings ({precision}, max_tokens={max_tokens})...")
            t0 = time.time()
            embs = embed_sequences(
                sequences, tokenizer, model, device,
                max_len=max_seq_len, max_tokens=max_tokens,
                layers=layers, n_layers=n_layers,
            )
            elapsed = time.time() - t0
            logger.info(f"  ✔ Embeddings done in {elapsed:.1f}s → {len(embs)} layer(s) x "
                        f"{next(iter(embs.values())).shape}")

            # Save to HDF5 — one group per species
            grp = h5.create_group(species)
            write_layer_datasets(grp, embs, layers, n_layers)
            grp.create_dataset("accessions",
                               data=np.array(accessions, dtype="S20"))
            grp.create_dataset("entries",
                               data=np.array(entries, dtype="S50"))
            grp.attrs["n_proteins"] = len(records)
            grp.attrs["fasta_path"] = fasta_path
            logger.info(f"  ✔ Saved {species} group to HDF5 ({len(records)} proteins)")

            global_idx += len(records)
            logger.info("")

    total_elapsed = time.time() - pipeline_t0
    fsize = os.path.getsize(args.output) / 1e6
    logger.info("=" * 70)
    logger.info(f"✔ ALL DONE — {global_idx} proteins embedded in {total_elapsed:.1f}s")
    logger.info(f"  Output file:  {args.output}")
    logger.info(f"  File size:    {fsize:.1f} MB")
    logger.info(f"  Log file:     embed_proteomes_prott5.log")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
