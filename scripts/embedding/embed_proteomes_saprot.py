#!/usr/bin/env python3
"""
Embed human + ape proteomes with SaProt (structure-aware, mean pooling).

SaProt represents each residue by a 2-character **SA token** = amino acid (UPPER)
+ Foldseek 3Di structural state (lower), e.g.  MdEvVpQp...  -> tokens M d, E v, ...
This is the natural "structure-aware sequence" space between the pure-sequence
(ProtT5 / ESM-2) and pure-structure (ProstT5-3Di) spaces.

Inputs (both already on the pool, keyed by the same UniProt accessions):
  - amino-acid proteome FASTAs           (Data/inputs/{human_proteome, ape_proteomes/*})
  - per-residue Foldseek 3Di FASTAs      (Data/inputs/3di_fasta/*_3di.fasta)

Masking: this uses the **raw 3Di** for every residue (no '#'). SaProt_650M_AF2 was
trained replacing the 3Di letter with '#' at low-pLDDT (<70) residues; we lack
per-residue pLDDT here, so we skip masking (a mild train/inference mismatch).
'#' is used only when a residue has no 3Di state available.

Output HDF5 matches the ProtT5 / ESM-2 scripts (per-species groups with
embeddings / accessions / entries) so it drops into the notebooks' _load_embeddings.
Only proteins present in BOTH the AA and 3Di FASTAs with equal length are embedded
(coverage ~= the AlphaFold-modelled subset).

Server / CUDA (intended):
    python scripts/embed_proteomes_saprot.py \
        --aa-dir ~/ape_proteomes --human-aa ~/human_proteome.fasta \
        --tdi-dir ~/3di_fasta \
        --model ~/models/SaProt_650M_AF2 \
        --output ~/proteome_embeddings_saprot_650m.h5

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
from transformers import EsmTokenizer, EsmModel

DEFAULT_MODEL = "westlake-repl/SaProt_650M_AF2"   # ESM2-650M architecture, 1280-d

# species -> (amino-acid FASTA basename under --aa-dir | absolute, 3Di FASTA basename)
SP_FILES = {
    "human":      ("__HUMAN__",                  "human_3di.fasta"),
    "chimpanzee": ("pan_troglodytes.fasta",      "pan_troglodytes_3di.fasta"),
    "bonobo":     ("pan_paniscus.fasta",         "pan_paniscus_3di.fasta"),
    "gorilla":    ("gorilla.fasta",              "gorilla_3di.fasta"),
    "orangutan":  ("pongo_abelii.fasta",         "pongo_abelii_3di.fasta"),
    "gibbon":     ("nomascus_leucogenys.fasta",  "nomascus_leucogenys_3di.fasta"),
}


DATA_ROOT = os.environ.get("PLM_DATA_ROOT", "/Volumes/pool-xenos/Data")


def parse_args():
    p = argparse.ArgumentParser(description="SaProt proteome embedding pipeline")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="SaProt checkpoint (HF name or local dir)")
    p.add_argument("--aa-dir", default=f"{DATA_ROOT}/inputs/ape_proteomes",
                   help="Directory with ape amino-acid proteome FASTAs")
    p.add_argument("--human-aa", default=f"{DATA_ROOT}/inputs/human_proteome.fasta",
                   help="Human amino-acid proteome FASTA")
    p.add_argument("--tdi-dir", default=f"{DATA_ROOT}/inputs/3di_fasta",
                   help="Directory with per-residue 3Di FASTAs (*_3di.fasta)")
    p.add_argument("--output",
                   default=f"{DATA_ROOT}/embeddings/proteome_embeddings_saprot_650m.h5")
    p.add_argument("--species", nargs="+", default=None,
                   help="Subset of species to embed (default: all)")
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default=None,
                   help="Default: fp32 on CUDA, fp16 on MPS/CPU")
    p.add_argument("--max-seq-len", type=int, default=2000, help="Truncate residues beyond this")
    p.add_argument("--max-tokens", type=int, default=None, help="Default 8000 CUDA, 4000 MPS")
    p.add_argument("--device", default=None)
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


# ── FASTA readers ────────────────────────────────────────────────────────────
def read_aa_fasta(path):
    """UniProt-style FASTA -> dict acc -> (entry_name, sequence)."""
    out = {}
    acc = entry = None
    parts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    out[acc] = (entry, "".join(parts))
                h = line[1:].split("|")
                acc = h[1] if len(h) >= 3 else h[0].split()[0]
                entry = h[2].split()[0] if len(h) >= 3 else acc
                parts = []
            else:
                parts.append(line)
    if acc is not None:
        out[acc] = (entry, "".join(parts))
    return out


def read_3di_fasta(path):
    """Foldseek 3Di FASTA (bare-accession headers) -> dict acc -> 3di sequence."""
    out = {}
    acc = None
    parts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    out[acc] = "".join(parts)
                acc = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if acc is not None:
        out[acc] = "".join(parts)
    return out


def build_sa_records(aa_map, tdi_map, max_len):
    """Interleave AA (upper) + 3Di (lower) into SA strings for shared, equal-length accs.
    Returns (accessions, entries, sa_strings, residue_lengths) and a skip summary."""
    accs, entries, sa, lens = [], [], [], []
    n_no3di = n_lenmismatch = 0
    for acc, (entry, seq) in aa_map.items():
        tdi = tdi_map.get(acc)
        if tdi is None:
            n_no3di += 1
            continue
        if len(tdi) != len(seq):
            n_lenmismatch += 1
            continue
        s = seq[:max_len].upper()
        d = tdi[:max_len].lower()
        sa_str = "".join(a + (c if c.isalpha() else "#") for a, c in zip(s, d))
        accs.append(acc); entries.append(entry); sa.append(sa_str); lens.append(len(s))
    return accs, entries, sa, lens, n_no3di, n_lenmismatch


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


# ── Embedding ────────────────────────────────────────────────────────────────
@torch.no_grad()
def embed_sa(sa_strings, lengths, tokenizer, model, device, max_tokens,
             layers=None, n_layers=None):
    """Mean-pool residue embeddings (excl. CLS/EOS). Length-sorted adaptive batching.
    `lengths` = residue counts (= #SA tokens). Returns {dataset_name: (N, D)} in
    original order, one entry per requested layer (see parse_layer_specs)."""
    n = len(sa_strings)
    n_layers = n_layers or model.config.num_hidden_layers
    layers = layers or [(n_layers, "embeddings")]
    need_hidden = any(k != n_layers for k, _ in layers)
    order = np.argsort(lengths)
    sa_sorted = [sa_strings[i] for i in order]
    len_sorted = [lengths[i] for i in order]

    out, i, done = {name: [] for _, name in layers}, 0, 0
    while i < n:
        mx = len_sorted[i]; j = i + 1
        while j < n:
            cand = max(mx, len_sorted[j])
            if cand * (j - i + 1) > max_tokens:
                break
            mx = cand; j += 1
        ids = tokenizer(sa_sorted[i:j], add_special_tokens=True, padding="longest",
                        return_tensors="pt")
        input_ids = ids["input_ids"].to(device)
        attn = ids["attention_mask"].to(device)
        res = model(input_ids=input_ids, attention_mask=attn,
                    output_hidden_states=need_hidden)
        pool = attn.clone()
        pool[:, 0] = 0                                   # drop CLS
        eos = attn.sum(1) - 1
        pool[torch.arange(pool.shape[0], device=device), eos] = 0   # drop EOS
        # hidden_states[k] = output of block k; the last block comes from
        # last_hidden_state, which carries the final layer norm.
        for k, name in layers:
            emb = res.last_hidden_state if k == n_layers else res.hidden_states[k]
            pm = pool.unsqueeze(-1).to(emb.dtype)
            pooled = (emb * pm).sum(1) / pm.sum(1).clamp(min=1)
            out[name].append(pooled.cpu().float().numpy())
        done += (j - i)
        if done % 500 < (j - i) or done == n:
            print(f"    {done:>7d} / {n}  ({100*done/n:.1f}%)  "
                  f"[batch={j-i}, padded={input_ids.shape[1]}]", flush=True)
        i = j
    unsort = np.argsort(order)
    return {name: np.concatenate(chunks, 0)[unsort] for name, chunks in out.items()}


def main():
    args = parse_args()
    device = get_device(args.device)
    is_cuda = device.type == "cuda"
    precision = args.precision or ("fp32" if is_cuda else "fp16")
    max_tokens = args.max_tokens or (8000 if is_cuda else 4000)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    want = set(args.species) if args.species else None
    keep_accs = None
    if args.accessions:
        with open(args.accessions) as fh:
            keep_accs = {line.strip() for line in fh if line.strip()}

    print("=" * 70)
    print("SaProt Proteome Embedding Pipeline (structure-aware, raw 3Di)")
    print("=" * 70)
    print(f"Model: {args.model} | Device: {device} | Precision: {precision} | "
          f"max_seq_len: {args.max_seq_len} | max_tokens: {max_tokens}")
    print(f"Accessions: {f'{len(keep_accs):,} from {args.accessions}' if keep_accs else 'all'}\n")

    print(f"Loading {args.model} tokenizer + encoder ...")
    tokenizer = EsmTokenizer.from_pretrained(args.model)
    model = EsmModel.from_pretrained(args.model, torch_dtype=dtype,
                                     add_pooling_layer=False).to(device).eval()
    # Sanity check: SA string must tokenise to 2-char SA tokens (1 per residue).
    probe = tokenizer.tokenize("MdEvVpQpL#")
    print(f"  tokenizer probe 'MdEvVpQpL#' -> {probe}")
    assert all(len(t) == 2 for t in probe), \
        "SaProt tokenizer did not split into 2-char SA tokens — check model/tokenizer."
    print(f"  ready: hidden={model.config.hidden_size} on {device}")
    n_layers = model.config.num_hidden_layers
    layers = parse_layer_specs(args.layers, n_layers)
    if args.max_block is not None:
        truncate_blocks(model.encoder, "layer", args.max_block, layers, n_layers)
    print("  layers: " + ", ".join(f"{name} (block {k}/{n_layers})" for k, name in layers) + "\n")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with h5py.File(args.output, "w") as h5:
        h5.attrs["model"] = args.model
        h5.attrs["precision"] = precision
        h5.attrs["max_seq_len"] = args.max_seq_len
        h5.attrs["masking"] = "none (raw 3Di)"
        h5.attrs["n_layers"] = n_layers
        h5.attrs["layers_saved"] = [name for _, name in layers]

        total = 0
        for sp, (aa_name, tdi_name) in SP_FILES.items():
            if want and sp not in want:
                continue
            aa_path = args.human_aa if aa_name == "__HUMAN__" else os.path.join(args.aa_dir, aa_name)
            tdi_path = os.path.join(args.tdi_dir, tdi_name)
            if not (os.path.exists(aa_path) and os.path.exists(tdi_path)):
                print(f"  ! Skipping {sp}: missing {aa_path if not os.path.exists(aa_path) else tdi_path}")
                continue
            print(f"--- {sp.upper()} {'-' * (50 - len(sp))}")
            aa_map = read_aa_fasta(aa_path)
            tdi_map = read_3di_fasta(tdi_path)
            accs, entries, sa, lens, n_no3di, n_mismatch = build_sa_records(
                aa_map, tdi_map, args.max_seq_len)
            print(f"  AA={len(aa_map):,} 3Di={len(tdi_map):,} -> SA={len(accs):,}  "
                  f"(skipped: no-3Di={n_no3di:,}, len-mismatch={n_mismatch:,})")
            if keep_accs is not None:
                idx = [i for i, a in enumerate(accs) if a in keep_accs]
                accs, entries = [accs[i] for i in idx], [entries[i] for i in idx]
                sa, lens = [sa[i] for i in idx], [lens[i] for i in idx]
                print(f"  {len(accs):,} kept (--accessions)")
            if not accs:
                continue
            t0 = time.time()
            embs = embed_sa(sa, lens, tokenizer, model, device, max_tokens,
                            layers=layers, n_layers=n_layers)
            print(f"  Done in {time.time()-t0:.1f}s -> "
                  f"{len(embs)} layer(s) x {next(iter(embs.values())).shape}")

            grp = h5.create_group(sp)
            write_layer_datasets(grp, embs, layers, n_layers)
            grp.create_dataset("accessions", data=np.array(accs, dtype="S20"))
            grp.create_dataset("entries", data=np.array(entries, dtype="S50"))
            grp.attrs["n_proteins"] = len(accs)
            total += len(accs)
            print()

    print("=" * 70)
    print(f"All done!  {total} proteins embedded -> {args.output}")
    print(f"File size: {os.path.getsize(args.output)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
