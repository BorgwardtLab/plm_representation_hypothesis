#!/bin/bash
#SBATCH --job-name=esm2_embed
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --time=14:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/Volumes/pool-xenos/logs/esm2_embed_%j.out
#SBATCH --error=/Volumes/pool-xenos/logs/esm2_embed_%j.err

set -euo pipefail

# ============================================================================
# ESM-2 Embedding of Human + Great Ape Proteomes
# Default checkpoint: facebook/esm2_t36_3B_UR50D
# ============================================================================

# Layers to save (embed_proteomes_*.py --layers): depths as a share of the transformer
# blocks, or block indices. 100% is written as "embeddings" (the last layer, as before);
# the others as embeddings_d25 / _d50 / _d75. Output goes to *_layers.h5 so the
# existing single-layer files (and the k-NN caches built from them) stay untouched.
LAYERS="25% 50% 75% 100%"

echo "========================================"
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: $SLURM_MEM_PER_NODE MB"
echo "========================================"

mkdir -p /Volumes/pool-xenos/logs /Volumes/pool-xenos/.hf_cache/transformers /Volumes/pool-xenos/.hf_cache/hub

# Keep HF downloads on pool storage (avoid home quota issues)
export HF_HOME=/Volumes/pool-xenos/.hf_cache
export TRANSFORMERS_CACHE=/Volumes/pool-xenos/.hf_cache/transformers
export HF_HUB_CACHE=/Volumes/pool-xenos/.hf_cache/hub

source /Volumes/pool-xenos/.venv/bin/activate

/usr/bin/time -v python scripts/embedding/embed_proteomes_esm2.py \
    --fasta-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/ape_proteomes \
    --human-fasta ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/human_proteome.fasta \
    --output ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_esm2_3b_layers.h5 \
    --layers ${LAYERS} \
    --model facebook/esm2_t36_3B_UR50D \
    --precision fp32 \
    --max-seq-len 2000 \
    --max-tokens 4000

# For 650M model (faster / less VRAM), switch to:
#   --model facebook/esm2_t33_650M_UR50D --max-tokens 8000

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
