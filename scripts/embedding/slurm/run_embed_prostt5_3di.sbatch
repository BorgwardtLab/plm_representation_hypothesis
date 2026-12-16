#!/bin/bash
#SBATCH --job-name=prostt5_3di
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --time=05:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/Volumes/pool-xenos/logs/prostt5_3di_%j.out
#SBATCH --error=/Volumes/pool-xenos/logs/prostt5_3di_%j.err

# ============================================================================
# ProstT5 Embedding of Great Ape Proteomes — 3Di Mode (<fold2AA>)
# ============================================================================
# 3Di sequences from Foldseek (lowercase structure alphabet)
# Uses <fold2AA> prefix → structural-context embeddings
# Fewer proteins than AA mode (only those with AlphaFold structures)
# Expected time: ~1h on H100 (fewer/shorter sequences than AA)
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
    --mode 3di \
    --3di-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/3di_fasta \
    --output ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_prostt5_3di_layers.h5 \
    --layers ${LAYERS} \
    --model-path Rostlab/ProstT5 \
    --precision fp32 \
    --max-seq-len 2000 \
    --max-tokens 8000 \
    --log /Volumes/pool-xenos/logs/prostt5_3di_embed.log

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
