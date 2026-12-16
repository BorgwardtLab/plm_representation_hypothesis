#!/bin/bash
#SBATCH --job-name=prostt5_embed
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/Volumes/pool-xenos/logs/prostt5_embed_%j.out
#SBATCH --error=/Volumes/pool-xenos/logs/prostt5_embed_%j.err

# ============================================================================
# ProstT5 Embedding of Great Ape Proteomes
# ============================================================================
# Same data as ProtT5 run (~237k proteins × 1024D)
# ProstT5 uses <AA2fold> prefix → structure-aware embeddings
# Model: Rostlab/ProstT5 (~1.2B params, fp32 ~4.6 GB VRAM)
# Expected time: ~2-3 hours on H100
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

# Point HF cache to pool (no quota issues)
export HF_HOME=/Volumes/pool-xenos/.hf_cache

source /Volumes/pool-xenos/.venv/bin/activate

python scripts/embedding/embed_proteomes_prostt5.py \
    --fasta-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/ape_proteomes \
    --human-fasta ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/human_proteome.fasta \
    --output ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_prostt5_layers.h5 \
    --layers ${LAYERS} \
    --model-path Rostlab/ProstT5 \
    --precision fp32 \
    --max-seq-len 2000 \
    --max-tokens 8000 \
    --log /Volumes/pool-xenos/logs/prostt5_embed.log

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
