# The PLM representation hypothesis

Code to reproduce the analyses in *Protein language models do not share a universal latent
space geometry* (Xenos, Stolz and Borgwardt, [bioRxiv 2026](https://doi.org/10.64898/2026.12.14.773857)): do protein language models (PLMs)
trained on sequence, on structure, or on both converge on the same representation of a
proteome? We compare eleven PLM embedding spaces of 100,128 proteins
from six hominoid species (human, chimpanzee, bonobo, gorilla, orangutan, gibbon), one
protein per gene, at three levels:

1. **Global alignment** (Figure 1): linear CKA and Procrustes between spaces, and the
   disorder / structural-confidence axis that carries most of the shared geometry.
2. **Local neighbourhoods** (Figure 2): mutual k-NN agreement between spaces, the
   composition of shared neighbours (orthologs, other homologs, none), and what survives
   when orthologs or every detectable homolog is masked.
3. **Disagreement and annotation transfer** (Figures 3 and 4): proteins whose neighbours
   differ between PLMs, what that flags (missing annotation, few homologs, low pLDDT), and
   a PLM ensemble for transferring Pfam / CATH labels without a detectable homolog.

The embeddings themselves are not redistributed (model licences). Everything needed to
regenerate them is here, and the inputs are on figshare.

## Data

| what | where |
|---|---|
| UniProt reference proteomes of the six species, Foldseek 3Di strings of their AlphaFold models, one-protein-per-gene table | figshare: https://doi.org/10.6084/m9.figshare.35275393 |
| PLM embeddings (eleven HDF5 files, ~10 GB) | generated locally with `scripts/embedding/`, see step 1 |
| Pfam, CATH and GO annotations | fetched from UniProt on first use and cached (`helper_functions.load_or_fetch_*`) |
| Ensembl Compara orthologs (supplementary check only) | BioMart / Compara exports, see `orthology_ensembl.ipynb` |
| Per-protein mean pLDDT of the AlphaFold models (`alphafold_plddt_all_species.csv`) | figshare deposit above |
| UniRef50 cluster size per pool protein (`uniref50_cluster_size.csv`, supplementary depth analyses) | figshare deposit above |

All code reads from one data root, given by the `PLM_DATA_ROOT` environment variable
(default `/Volumes/pool-xenos/Data`), with this layout:

```
$PLM_DATA_ROOT/
  inputs/
    human_proteome.fasta
    ape_proteomes/{pan_troglodytes,pan_paniscus,gorilla,pongo_abelii,nomascus_leucogenys}.fasta
    3di_fasta/{human,pan_troglodytes,pan_paniscus,gorilla,pongo_abelii,nomascus_leucogenys}_3di.fasta
    gene_one_per_gene_mapping.csv
    alphafold_plddt_all_species.csv
    uniref50_cluster_size.csv
    ensembl_compara/                 (optional, supplementary)
  embeddings/
    proteome_embeddings_{esm2_8m,esm2_35m,esm2_150m,esm2_650m,esm2_3b,esmc_300m,esmc_600m,
                         prott5,prostt5,prostt5_3di,saprot_650m}.h5
  annotations/                       (filled on first use)
  nn_cache/  v2_cache/               (filled by the notebooks)
```

The figshare files are flat; sort them into `inputs/` as above. Point the code at your copy
with

```bash
export PLM_DATA_ROOT=/your/data        # before starting Jupyter or any script
```

When the root is missing, the annotation and neighbour caches fall back to `./.cache/` inside the
repository; the embeddings and inputs have no fallback.

## Environment

Python 3.12. The analysis notebooks need only the CPU stack:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Embedding generation needs a GPU environment (`requirements-embed.txt`) and the
pool-wide homology searches need [MMseqs2](https://github.com/soedinglab/MMseqs2)
(v18) and [Foldseek](https://github.com/steineggerlab/foldseek) on the `PATH`.
The SLURM wrappers under `scripts/embedding/slurm/` keep our cluster's venv, log and
HuggingFace-cache paths; adapt those lines to your site, the data paths follow `PLM_DATA_ROOT`.

## Reproducing the analysis

Run the steps in order. Each notebook caches its expensive intermediates (k-NN graphs,
pool matrices, CKA tables) under the data root or `./.cache/`, so re-runs are fast.

### 1. Embed the proteomes

One HDF5 file per PLM, mean-pooled last-layer embeddings (special tokens excluded,
sequences truncated at 2,000 residues, fp32). `scripts/embedding/slurm/` holds the SLURM
jobs we used on a single H100; the plain commands are:

```bash
S=scripts/embedding; IN=$PLM_DATA_ROOT/inputs; OUT=$PLM_DATA_ROOT/embeddings
A="--fasta-dir $IN/ape_proteomes --human-fasta $IN/human_proteome.fasta --precision fp32 --max-seq-len 2000"

python $S/embed_proteomes_prott5.py  $A --model-path Rostlab/prot_t5_xl_uniref50 --output $OUT/proteome_embeddings_prott5.h5
python $S/embed_proteomes_prostt5.py $A --model-path Rostlab/ProstT5 --output $OUT/proteome_embeddings_prostt5.h5
python $S/embed_proteomes_prostt5.py --mode 3di --3di-dir $IN/3di_fasta --model-path Rostlab/ProstT5 \
       --precision fp32 --max-seq-len 2000 --output $OUT/proteome_embeddings_prostt5_3di.h5
for m in 8M:esm2_t6_8M_UR50D 35M:esm2_t12_35M_UR50D 150M:esm2_t30_150M_UR50D 650M:esm2_t33_650M_UR50D 3B:esm2_t36_3B_UR50D; do
  python $S/embed_proteomes_esm2.py $A --model facebook/${m#*:} --output $OUT/proteome_embeddings_esm2_$(echo ${m%%:*} | tr A-Z a-z).h5
done
python $S/embed_proteomes_esmc.py $A --model esmc_300m --output $OUT/proteome_embeddings_esmc_300m.h5
python $S/embed_proteomes_esmc.py $A --model esmc_600m --output $OUT/proteome_embeddings_esmc_600m.h5
python $S/embed_proteomes_saprot.py --aa-dir $IN/ape_proteomes --human-aa $IN/human_proteome.fasta --tdi-dir $IN/3di_fasta \
       --precision fp32 --max-seq-len 2000 --output $OUT/proteome_embeddings_saprot_650m.h5
```

Every file has one group per species with `embeddings` (float32, n × d), `accessions` and
`entries`. The 3Di strings and the gene table are on figshare; to rebuild them from
scratch use `scripts/embedding/fetch_3di_foldseek.py` (AlphaFold DB models through
Foldseek) and `scripts/build_gene_representatives.py` (longest isoform per gene, ties to
Swiss-Prot).

### 2. Pool matrices, k-NN graphs and the homology baselines

- `comparing_PLM_spaces.ipynb`, **Setup section**: intersects the gene table with the
  eleven embedding files to define the 100,128-protein pool, writes the per-space
  matrices to `.cache/pool_matrices/` and the Euclidean 50-NN graphs to `nn_cache/`.
- `pool_redundancy_control.ipynb`: MMseqs2 searches on the pool. Sections 6d to 6f build
  the sequence 10-NN graph, the 3Di 10-NN graph (Foldseek's 3Di substitution matrix) and
  the full homolog graph (`.cache/mmseqs_pool/*_ms5000.*`) that every "homologs masked"
  analysis uses. The earlier sections are the per-species redundancy control.

### 3. The analyses

| notebook / script | what it computes | writes |
|---|---|---|
| `comparing_PLM_spaces.ipynb` | CKA, Procrustes, axis removal, anisotropy, mutual k-NN under three candidate sets, ortholog precision / recall, same-species enrichment | `paper/data/main_figures_data.pkl`, `supp_*.csv`, `supp_local_data.pkl`, `supp_nn_fn_*` |
| `representational_disagreement.ipynb` | per-protein disagreement U, its relation to annotation, homolog count and pLDDT; Pfam / CATH transfer, confidence AUROCs, the PLM ensemble | `paper/data/main_fig3_data.pkl`, `main_fig4_data.pkl`, `label_vote_data.pkl`, `supp_fig3_data.pkl`, `supp_fig2d_masked.pkl`, `ensemble_*.pkl` |
| `orthology_ensembl.ipynb` | the same retrieval and transfer numbers with Ensembl Compara orthologs instead of gene symbols | `paper/data/supp_orthology_ensembl.pkl` |
| `scripts/procrustes_codinggenes.py` | Procrustes alignment score between all space pairs | `paper/data/procrustes_codinggenes.*` |
| `scripts/rank_composition_codinggenes.py` | ortholog / other homolog / none at neighbour ranks 1 to 10 | `paper/data/rank_composition_codinggenes.*` |
| `scripts/check_ensembl_orthology.py` | read-only comparison of symbol-matched and Compara ortholog pairs | stdout |

The exported `paper/data/` files are committed, so the figure notebooks run without
steps 1 to 3.

### 4. Figures

`main_figures.ipynb` (Figures 1 to 4) and `supplementary_figures.ipynb` read only
`paper/data/` and write to `paper/figures/main/` and `paper/figures/supplementary/`.
The supplementary notebook has a "Kept for reference" section at the end with panels
that are not in the paper.

## Layout

```
helper_functions.py        shared loaders, caches (UniProt annotations, k-NN graphs), plotting
scripts/embedding/         embedding generation (one script per PLM family) + SLURM examples
scripts/                   gene representatives, Procrustes, rank composition, Ensembl check
*.ipynb                    the analyses, in the order above
paper/data/                exported numbers behind every figure
paper/figures/             figure output (regenerated by the figure notebooks)
```

## Citation

Alexandros Xenos, Bernadette J. Stolz and Karsten Borgwardt. *Protein language models do
not share a universal latent space geometry.* bioRxiv, 2026.
https://doi.org/10.64898/2026.12.14.773857

## Licence

Code: MIT (see `LICENSE`). The proteomes are redistributed from UniProt (CC BY 4.0), the
3Di strings derive from AlphaFold Database models (CC BY 4.0). Model weights are subject
to their own licences (Rostlab, Meta ESM, EvolutionaryScale, Westlake SaProt).
