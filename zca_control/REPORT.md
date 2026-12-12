# ZCA-whitening robustness control

Written 11 December 2026. Code: `zca_control/` (package at the repository root). All runs use
the identical 100,128-protein pool, the identical gene-symbol and MMseqs2 (`--max-seqs 5000`)
masks, k = 10 for transfer and agreement, top-50 candidates, the ensemble rule used in the
paper (families proposed by more than half as many PLMs as the top family), and seed 0
wherever randomness enters (Mantel permutations). Nothing was tuned.

Runs: `raw`, `zca` (fit on the full pool), `zca_orthofit` (fit on one protein per ortholog
group, 24,728 rows, applied to all), `abtt` (centre, project out the top k = max(1, d // 100)
principal components); each with Euclidean and cosine k-NN except `zca_orthofit` (Euclidean
only). Per run: `results_zca/<variant>/<metric>/` holds `results.pkl`, `transfer_summary.csv`,
`ensemble.csv`, `cka.csv`, `mknn_cat_*.csv`, `precision_at_k.csv`, `recall_at_k.csv`,
`timing.csv`. Whitened matrices (float32) are in `matrices/`, k-NN graphs in `nn_cache/`.

Tables: `summary_table.csv` (raw vs every variant), `per_model_table.csv` (participation
ratio, PC1 share, single-PLM F1 per run and candidate set), `moved.csv` (every summary entry
that moved by more than 0.05 overlap / AUROC / CKA / rho or 2 F1 points vs raw / Euclidean),
`whitening_checks.csv`, `whitening_checks_eigenbasis.csv`, `baseline_reproduction.csv`.

## Step 0: raw baseline reproduced

`python -m zca_control.compare_baseline`: the raw / Euclidean run reproduces the saved
numbers of `paper/data/main_figures_data.pkl`, `main_fig4_data.pkl` and `label_vote_data.pkl`
to floating-point precision: mutual k-NN (max |diff| 2e-16), ortholog precision / recall (0),
linear CKA (3e-7), transfer coverage and accuracy (0), all eight AUROCs per space and
condition (0), single-PLM and ensemble F1 (0), Mantel rho over all 55 pairs (0). The saved
cross-family Mantel rho is not comparable because the figure uses three families (41 cross
pairs) and this control uses five (43); both values are reported.

## Step 1: whitening checks

| space | d | participation ratio | PC1 variance share | eigenvalues < 1e-8 |
|---|---|---|---|---|
| ESM-2 8M | 320 | 12.5 | 0.227 | 1 |
| ESM-2 35M | 480 | 9.7 | 0.277 | 1 |
| ESM-2 150M | 640 | 9.4 | 0.261 | 1 |
| ESM-2 650M | 1280 | 4.9 | 0.431 | 1 |
| ESM-2 3B | 2560 | 5.9 | 0.398 | 1 |
| ESM-C 300M | 960 | 3.8 | 0.492 | 1 |
| ESM-C 600M | 1152 | 4.1 | 0.471 | 1 |
| ProtT5 | 1024 | 39.4 | 0.100 | 0 |
| ProstT5 | 1024 | 10.2 | 0.272 | 16 |
| SaProt | 1280 | 9.5 | 0.284 | 1 |
| ProstT5-3Di | 1024 | 8.7 | 0.295 | 18 |

Covariance of X_zca on the fit rows: the identity to 1.5e-9 in every direction whose
eigenvalue was not floored (`whitening_checks_eigenbasis.csv`, both fit sets). Along the
floored directions the variance is about 1e-8 instead of 1, by construction of the floor:
every ESM-2, ESM-C and SaProt space has exactly one zero eigenvalue (about 1e-16, one
linearly dependent output dimension), ProstT5 and ProstT5-3Di have 16 and 18 eigenvalues of
about 1e-11. In the original basis this shows up as a maximum deviation of 6e-3 (ESM-2 8M)
to 1.0 (ProstT5, ProstT5-3Di). So the check passes on the whitened subspace and cannot pass
on the floored one; the 1e-8 floor was kept as specified. ProtT5 passes outright (2e-12).

The ortholog-group fit changes the spectra only slightly (PR 10.6 vs 12.5 for ESM-2 8M,
35.6 vs 39.4 for ProtT5) and every downstream number by at most 1.2 F1 points.

All-but-the-top removes k = 3 to 25 PCs per space, which carry 41 % (ESM-2 8M, ProtT5) to
83 % (ESM-C 600M) of the variance.

Whitening cost: 1 to 25 s per space, peak RSS 4.7 GB (6.0 GB for the ortholog fit).

## Step 2: what changes (raw / Euclidean -> ZCA / Euclidean, unless stated)

Headline numbers, homologs masked (remote-homology regime); the full grid is in
`summary_table.csv`.

| quantity | raw / Eucl | raw / cos | ZCA / Eucl | ZCA / cos | ZCA-orthofit / Eucl | ABTT / Eucl | ABTT / cos |
|---|---|---|---|---|---|---|---|
| median single-PLM F1 | 16.8 | 17.5 | 22.0 | 33.5 | 20.8 | 21.7 | 23.6 |
| best single-PLM F1 | 23.9 | 24.7 | 27.0 | 37.1 | 27.2 | 30.7 | 36.1 |
| PLM ensemble F1 | 27.1 | 28.0 | 31.5 | 39.3 | 31.0 | 32.1 | 34.4 |
| ensemble lead over best PLM | +3.2 | +3.3 | +4.5 | +2.2 | +3.8 | +1.4 | **-1.7** |
| AUROC agreement (median PLM, <=10 hom) | 0.796 | 0.804 | 0.877 | 0.805 | 0.882 | 0.825 | 0.801 |
| AUROC own relative distance | 0.687 | 0.701 | 0.807 | 0.678 | 0.802 | 0.690 | 0.671 |
| AUROC own distance | 0.599 | 0.531 | 0.579 | 0.760 | 0.556 | 0.593 | 0.653 |
| AUROC homolog count | 0.555 | 0.557 | 0.557 | 0.561 | 0.557 | 0.562 | 0.562 |
| mutual k-NN @10 seq/seq | 0.125 | 0.135 | 0.127 | 0.306 | 0.128 | 0.155 | 0.192 |
| mutual k-NN @10 seq/AA+3Di | 0.102 | 0.111 | 0.104 | 0.305 | 0.106 | 0.141 | 0.176 |
| mutual k-NN @10 seq/3Di | 0.066 | 0.073 | 0.093 | 0.233 | 0.093 | 0.109 | 0.134 |
| mean CKA within / cross family | 0.61 / 0.43 | same | 0.27 / 0.23 | same | 0.27 / 0.24 | 0.40 / 0.30 | same |
| CKA family gap, exact p (83,160 relabelings) | 0.0024 | | 0.0012 | | 0.0016 | 0.0136 | |
| Mantel rho, all 55 pairs | 0.756 | 0.735 | 0.624 | 0.814 | 0.714 | 0.623 | 0.559 |

### Conclusions that are unchanged

- **Whitening helps retrieval, as in Bouras & Edwards.** Ortholog precision@5 rises from
  0.908 to 0.935 (mean over PLMs), Pfam F1 rises in every candidate set and for 8 of 11 PLMs
  (homologs masked, Euclidean; ProstT5 and ESM-2 3B fall, SaProt is unchanged), and the agreement between PLMs rises: mutual k-NN @10 with all
  proteins goes from 0.56 to 0.65 (seq/seq) and with orthologs masked from 0.28 to 0.41.
- **Agreement between PLMs remains the best confidence signal** for a transfer in the
  remote-homology regime: median AUROC 0.80 -> 0.88 (ZCA / Euclidean), and agreement beats
  the model's own relative distance and own distance in 11 of 11 PLMs in every run except
  ABTT / cosine (10 of 11 for own distance). Homolog count stays at chance (0.56).
- **The PLM ensemble beats the best single PLM** under ZCA (lead +4.5 F1 Euclidean, +2.2
  cosine), ZCA-orthofit (+3.8) and ABTT / Euclidean (+1.4), with homologs masked. Its vote
  share remains a good confidence score (AUROC 0.84 under ZCA / Euclidean vs 0.78 raw).
- **Family structure of the global geometry survives.** Within-family CKA stays above
  cross-family CKA under every variant, with exact permutation p between 0.001 and 0.014
  (five families, exhaustive relabelling). On fully whitened spaces linear CKA reduces to a
  CCA-type similarity (mean squared canonical correlation up to normalisation), so the
  absolute values (0.27 within, 0.23 cross) are not comparable with the raw ones (0.61,
  0.43); only the gap and its p-value are.
- **Local agreement tracks global alignment.** Mantel rho between CKA and masked mutual k-NN
  @10 stays positive over all 55 pairs in every run (0.56 to 0.81; permutation p <= 0.0015).
  Over the cross-family pairs alone it weakens under ZCA / Euclidean (rho 0.46, p = 0.064)
  and ABTT / cosine (0.50, p = 0.026); the raw value is 0.67 (p = 0.0002).
- **The modality ordering of the masked mutual k-NN is unchanged**: seq/seq > seq/AA+3Di >
  seq/3Di in every run.

### Numbers that moved beyond the thresholds (full list: `moved.csv`, 115 entries)

- **Mutual k-NN** rises by 0.06 to 0.13 (Euclidean) and 0.13 to 0.24 (cosine) under every
  variant with all proteins and with orthologs masked. With homologs masked it is unchanged
  under ZCA / Euclidean (0.125 -> 0.127 seq/seq; seq/3Di +0.03) but rises to 0.23 to 0.31
  under ZCA / cosine and to 0.13 to 0.19 under ABTT / cosine.
- **F1** rises by 3 to 10 points (Euclidean) and 7 to 17 points (ZCA / cosine) with
  orthologs or homologs masked. Nothing moves with all candidates (all above 97.7).
- **AUROC of agreement** +0.08 (ZCA / Euclidean, ZCA-orthofit), **own relative distance**
  +0.12 (same two runs); **own distance** +0.16 under ZCA / cosine and -0.07 under raw /
  cosine. Under ZCA / cosine own distance (0.76) overtakes own relative distance (0.68),
  reversing the order of those two secondary signals; agreement stays on top.
- **CKA** drops by 0.19 to 0.33 under ZCA and 0.13 to 0.21 under ABTT (see the CCA note).
- **Mantel rho** -0.13 (ZCA / Euclidean, ABTT / Euclidean), -0.20 (ABTT / cosine), +0.06
  (ZCA / cosine); cross-family rho ranges from 0.46 to 0.91 across runs.

### Reversals

- **ABTT with cosine distance: the best single PLM beats the ensemble.** ESM-2 3B reaches
  F1 36.1 with homologs masked against 34.4 for the ensemble (lead -1.7), and 79.9 vs 79.2
  with orthologs masked. In every other run the ensemble leads. Under this variant ESM-2 3B
  also becomes the best PLM in all masked settings (raw: ProtT5).
- **ESM-2 3B under ZCA / Euclidean collapses** from F1 20.4 to 9.8 with homologs masked (and
  ESM-C 600M falls to 10.7), while under ZCA / cosine the same model is the best of all at
  37.1. Full whitening gives all 2,560 directions unit variance, so Euclidean distance is
  dominated by the ~2,500 low-variance directions; cosine on the whitened vectors does not
  suffer from this. This is the one implausible-looking number; it is reported as computed
  and is reproducible from `matrices/zca_ESM2-3B.npy`.
- **The best-PLM identity changes**: ProtT5 (raw) -> ESM-2 150M (ZCA / Euclidean) ->
  ESM-2 3B (ZCA / cosine, ABTT). The paper's claim "ensemble > best single PLM" therefore
  holds under five of the six whitened runs and fails under ABTT / cosine.

### Caveats

- The mutual k-NN rows are the homolog-survivor rows of each run (proteins with >= k
  neighbours left after masking in every space), as in the paper. That set depends on the
  k-NN graphs and so differs between runs (73.7 % of the pool at k = 10 for raw / Euclidean,
  65.8 % to 69.2 % for the whitened runs). Transfer, F1 and AUROC use fixed query sets
  (94,636 Pfam queries; common queries for F1), identical across runs.
- The Euclidean-vs-cosine difference is as large as the whitening effect, so the two
  should be reported as separate controls.
- Only Pfam labels were run; CATH was not requested.

## Runtime and memory

Per run (11 spaces): k-NN 2 to 6 s per space from cache (raw / Euclidean) and 28 to 165 s
per space when built (median 36 s; one 752 s outlier for ESM-2 8M under ZCA / cosine while a
second process was running); mutual k-NN 35 to 46 s; transfer + ensemble 80 to 120 s; CKA +
permutation tests about 3 min; Mantel about 1 min. Totals 9 to 23 min per run, peak RSS 8.3
GB (raw) to 10.4 GB (ZCA). Per-space k-NN timings and the RSS trace are in each
`timing.csv`.
