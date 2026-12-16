#!/bin/bash
#SBATCH --job-name=embed_all
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --output=/Volumes/pool-xenos/logs/embed_all_%j.out
#SBATCH --error=/Volumes/pool-xenos/logs/embed_all_%j.err

# Layers to save (embed_proteomes_*.py --layers): depths as a share of the transformer
# blocks, or block indices. 100% is written as "embeddings" (the last layer, as before);
# the others as embeddings_d25 / _d50 / _d75. Output goes to *_layers.h5 so the
# existing single-layer files (and the k-NN caches built from them) stay untouched.
LAYERS="25% 50% 75% 100%"

echo "========================================"
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "========================================"

# Activate environment
source /Volumes/pool-xenos/.venv/bin/activate

# Run embedding for ALL species (human + apes)
cd /Volumes/pool-xenos
python scripts/embedding/embed_proteomes_prott5.py \
    --fasta-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/ape_proteomes \
    --human-fasta ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/human_proteome.fasta \
    --output ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_prott5_layers.h5 \
    --layers ${LAYERS} \
    --model-path /Volumes/pool-xenos/prot_t5_xl_uniref50 \
    --precision fp32 \
    --max-tokens 8000 \
    --max-seq-len 2000

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
