#!/usr/bin/env python3
"""
Embed human + ape proteomes with ESM C (ESM Cambrian, mean pooling), via the
EvolutionaryScale `esm` SDK.

Sibling of embed_proteomes_esm2.py: identical FASTA reader, HDF5 layout, species
map, and pooling philosophy (mean over RESIDUE embeddings, EXCLUDING the BOS/EOS
special tokens), so the output drops straight into the notebooks' `_load_embeddings`.

The model is swappable via --model:
  - esmc_300m  -> 960-d   (open weights, downloads from HF hub on first use)
  - esmc_600m  -> 1152-d  (open weights)
  (esmc_6b is Forge/SageMaker-only and is NOT supported by this local script.)

Per protein it stores:
  - ESM C embedding (mean over residues, EXCLUDING BOS/EOS); dim depends on model
  - species label, UniProt accession, entry name

Sequences longer than --max-seq-len are truncated to bound the O(L^2) attention
cost (default 2000, matching the ProtT5 / ESM-2 CUDA runs).

Usage (server / CUDA):
    python scripts/embed_proteomes_esmc.py \
        --model esmc_600m \
        --fasta-dir /Volumes/pool-xenos/Data/inputs/ape_proteomes \
        --human-fasta /Volumes/pool-xenos/Data/inputs/human_proteome.fasta \
        --output /Volumes/pool-xenos/Data/embeddings/proteome_embeddings_esmc_600m.h5

Smoke test on one species first:
    python scripts/embed_proteomes_esmc.py --model esmc_300m --species human \
        --output /Volumes/pool-xenos/Data/embeddings/esmc_human_only.h5

Intermediate layers (--layers): one forward pass, one dataset per requested layer.
    --layers 25% 50% 75% 100%   -> embeddings_d25, embeddings_d50, embeddings_d75, embeddings
    --layers 8 16               -> embeddings_layer08, embeddings_layer16
Depths round to the nearest transformer block; each dataset records its block,
n_layers and depth_pct as attributes. The last block is always written as
"embeddings" (final layer-normed output, identical to the single-layer runs).
Default: 100% only.
"""

import os, time, argparse
import numpy as np
import h5py
import torch

from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig

DEFAULT_MODEL = "esmc_600m"   # 600M, 1152-d

# Known open-weight ESM C checkpoints and their embedding dims (for a sanity check).
_ESMC_DIMS = {"esmc_300m": 960, "esmc_600m": 1152}


def parse_args():
    p = argparse.ArgumentParser(description="ESM C proteome embedding pipeline")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   choices=["esmc_300m", "esmc_600m"],
                   help="Open-weight ESM C checkpoint (esmc_300m [960-d], "
                        "esmc_600m [1152-d])")
    p.add_argument("--fasta-dir",
                   default="/Volumes/pool-xenos/Data/inputs/ape_proteomes",
                   help="Directory with ape proteome FASTA files")
    p.add_argument("--human-fasta",
                   default="/Volumes/pool-xenos/Data/inputs/human_proteome.fasta",
                   help="Path to human proteome FASTA")
    p.add_argument("--output",
                   default="/Volumes/pool-xenos/Data/embeddings/proteome_embeddings_esmc_600m.h5",
                   help="Output HDF5 path")
    p.add_argument("--accessions", default=None,
                   help="Text file with one UniProt accession per line: embed only these "
                        "proteins (e.g. the CKA pool). Default: every protein")
    p.add_argument("--species", nargs="+", default=None,
                   help="Subset of species to embed (default: all). "
                        "Choices: human chimpanzee bonobo gorilla orangutan gibbon")
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default=None,
                   help="Model precision (default: fp32 on CUDA, fp32 on CPU). "
                        "Pooling is always accumulated in fp32.")
    p.add_argument("--max-seq-len", type=int, default=2000,
                   help="Truncate sequences longer than this (default: 2000)")
    p.add_argument("--device", default=None,
                   help="Device: cuda or cpu (auto-detected if omitted)")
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
    return torch.device("cpu")


# ── FASTA reader (identical to embed_proteomes_esm2.py) ──────────────────────
def read_fasta(path):
    """Read FASTA -> list of (accession, entry_name, sequence)."""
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
    return records


# ── Embedding function ───────────────────────────────────────────────────────
@torch.no_grad()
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


def esmc_n_layers(client, device):
    """Number of transformer blocks, read off a probe forward pass. Fails fast (before
    hours of compute) if this SDK version does not return per-block hidden states as
    (n_layers, 1, L, D)."""
    cfg = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True)
    hs = client.logits(client.encode(ESMProtein(sequence="MKTAYIAKQRQISFVKSHFSRQ")), cfg).hidden_states
    if hs is None or hs.dim() != 4 or hs.shape[1] != 1:
        raise RuntimeError(f"unexpected ESM C hidden_states: "
                           f"{None if hs is None else tuple(hs.shape)}; expected (n_layers, 1, L, D)")
    n_blocks = len(getattr(getattr(client, "transformer", None), "blocks", [])) or hs.shape[0]
    if hs.shape[0] != n_blocks:
        raise RuntimeError(f"hidden_states has {hs.shape[0]} layers, model has {n_blocks} blocks")
    return int(hs.shape[0])


def embed_sequences(sequences, client, device, max_len=2000, expected_dim=None,
                    layers=None, n_layers=None):
    """
    Embed protein sequences with ESM C (mean pooling over RESIDUE embeddings,
    excluding BOS/EOS). The ESM C SDK encodes one sequence at a time
    (client.encode consumes a single ESMProtein), so we loop sequentially and
    pool each protein independently. Returns {dataset_name: (N, D)} in the
    ORIGINAL order, one entry per requested layer (see parse_layer_specs).

    The last block comes from `embeddings` (after the final norm, as before); block
    k < n_layers from hidden_states[k - 1] (the SDK stacks one entry per block,
    with no token-embedding entry).

    Pooling accumulates in fp32 regardless of model precision, so reduced-
    precision runs don't lose low-order bits over long sequences -- keeps the
    space numerically comparable to the fp32 ESM-2 / ProtT5 embeddings.
    """
    n = len(sequences)
    layers = layers or [(n_layers, "embeddings")]
    need_hidden = any(k != n_layers for k, _ in layers)
    cfg = LogitsConfig(sequence=True, return_embeddings=True,
                       return_hidden_states=need_hidden)

    out = None  # {name: (N, D)}, allocated once we know D
    t0 = time.time()

    for k, seq in enumerate(sequences):
        seq = seq[:max_len].upper()

        # Empty sequence guard: an all-zero row would masquerade as a kNN outlier.
        if len(seq) == 0:
            if out is None and expected_dim is not None:
                out = {name: np.zeros((n, expected_dim), dtype=np.float32) for _, name in layers}
            if out is not None:
                for arr in out.values():
                    arr[k] = 0.0
            continue

        protein_tensor = client.encode(ESMProtein(sequence=seq))
        res = client.logits(protein_tensor, cfg)
        for blk, name in layers:
            if blk == n_layers:
                emb = res.embeddings[0]                      # (L+2, D), final norm applied
            elif blk == 0:                                   # token embeddings (not in hidden_states)
                with torch.no_grad():
                    emb = client.embed(protein_tensor.sequence.unsqueeze(0))[0]
            else:
                emb = res.hidden_states[blk - 1, 0]          # (L+2, D), output of block blk
            emb = emb.float()                                # fp32 for pooling

            # Drop BOS (index 0) and EOS (index -1); mean over residues only.
            residues = emb[1:-1]                             # (L, D)
            pooled = residues.mean(dim=0).cpu().numpy()      # (D,)

            if out is None:
                D = pooled.shape[0]
                if expected_dim is not None and D != expected_dim:
                    print(f"    ! WARNING: embedding dim {D} != expected {expected_dim}")
                out = {nm: np.zeros((n, D), dtype=np.float32) for _, nm in layers}
            out[name][k] = pooled

        done = k + 1
        if done % 500 == 0 or done == n:
            rate = done / max(time.time() - t0, 1e-9)
            print(f"    {done:>7d} / {n}  ({100 * done / n:.1f}%)"
                  f"  [{rate:.1f} seq/s]", flush=True)

    if out is None:                          # every sequence empty (shouldn't happen)
        out = {name: np.zeros((n, expected_dim or 0), dtype=np.float32) for _, name in layers}
    return out


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = get_device(args.device)
    is_cuda = device.type == "cuda"

    precision = args.precision or "fp32"
    torch_dtype = {"fp32": torch.float32, "fp16": torch.float16,
                   "bf16": torch.bfloat16}[precision]
    expected_dim = _ESMC_DIMS.get(args.model)

    species_map = {
        args.human_fasta: "human",
        os.path.join(args.fasta_dir, "pan_troglodytes.fasta"): "chimpanzee",
        os.path.join(args.fasta_dir, "pan_paniscus.fasta"): "bonobo",
        os.path.join(args.fasta_dir, "gorilla.fasta"): "gorilla",
        os.path.join(args.fasta_dir, "pongo_abelii.fasta"): "orangutan",
        os.path.join(args.fasta_dir, "nomascus_leucogenys.fasta"): "gibbon",
    }
    want = set(args.species) if args.species else None
    keep_accs = None
    if args.accessions:
        with open(args.accessions) as fh:
            keep_accs = {line.strip() for line in fh if line.strip()}

    print("=" * 70)
    print("ESM C Proteome Embedding Pipeline (EvolutionaryScale SDK)")
    print("=" * 70)
    print(f"Model:        {args.model}")
    print(f"Device:       {device}")
    print(f"Precision:    {precision}")
    print(f"Max seq len:  {args.max_seq_len}")
    print(f"Expected dim: {expected_dim}")
    print(f"Species:      {sorted(want) if want else 'all'}")
    print(f"Accessions:   {f'{len(keep_accs):,} from {args.accessions}' if keep_accs else 'all'}")
    print(f"Output:       {args.output}\n")

    print(f"Loading {args.model} (weights download from HF hub on first use)...")
    client = ESMC.from_pretrained(args.model).to(device).eval()
    if precision != "fp32":
        client = client.to(torch_dtype)
    print(f"  Model ready on {device} ({precision})")
    n_layers = esmc_n_layers(client, device)
    layers = parse_layer_specs(args.layers, n_layers)
    if args.max_block is not None:
        truncate_blocks(client.transformer, "blocks", args.max_block, layers, n_layers)
    print("  Layers: " + ", ".join(f"{name} (block {k}/{n_layers})" for k, name in layers) + "\n")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with h5py.File(args.output, "w") as h5:
        h5.attrs["precision"] = precision
        h5.attrs["max_seq_len"] = args.max_seq_len
        h5.attrs["device"] = str(device)
        h5.attrs["model"] = args.model
        h5.attrs["n_layers"] = n_layers
        h5.attrs["layers_saved"] = [name for _, name in layers]

        total = 0
        for fasta_path, species in species_map.items():
            if want and species not in want:
                continue
            if not os.path.exists(fasta_path):
                print(f"  ! Skipping {species}: {fasta_path} not found")
                continue
            print(f"--- {species.upper()} {'-' * (50 - len(species))}")
            print(f"  Reading {fasta_path}")
            records = read_fasta(fasta_path)
            print(f"  {len(records)} proteins read")
            if keep_accs is not None:
                records = [r for r in records if r[0] in keep_accs]
                print(f"  {len(records)} kept (--accessions)")
                if not records:
                    continue

            accessions = [r[0] for r in records]
            entries = [r[1] for r in records]
            sequences = [r[2] for r in records]

            print(f"  Embedding with ESM C ({precision})...")
            t0 = time.time()
            embs = embed_sequences(sequences, client, device,
                                   max_len=args.max_seq_len,
                                   expected_dim=expected_dim,
                                   layers=layers, n_layers=n_layers)
            print(f"  Done in {time.time() - t0:.1f}s  ->  "
                  f"{len(embs)} layer(s) x {next(iter(embs.values())).shape}")

            # Sanity gate: flag all-zero rows (empty seqs / failures).
            zero_rows = int((np.abs(next(iter(embs.values()))).sum(axis=1) == 0).sum())
            if zero_rows:
                print(f"  ! {zero_rows} all-zero embedding row(s) detected")

            grp = h5.create_group(species)
            write_layer_datasets(grp, embs, layers, n_layers)
            grp.create_dataset("accessions", data=np.array(accessions, dtype="S20"))
            grp.create_dataset("entries", data=np.array(entries, dtype="S50"))
            grp.attrs["n_proteins"] = len(records)
            grp.attrs["fasta_path"] = fasta_path
            total += len(records)
            print()

    print("=" * 70)
    print(f"All done!  {total} proteins embedded -> {args.output}")
    print(f"File size: {os.path.getsize(args.output) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
