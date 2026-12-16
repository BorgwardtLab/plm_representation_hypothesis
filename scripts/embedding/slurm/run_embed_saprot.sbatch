#!/bin/bash
#SBATCH --job-name=embed_saprot
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=/Volumes/pool-xenos/logs/embed_saprot_%j.out
#SBATCH --error=/Volumes/pool-xenos/logs/embed_saprot_%j.err

set -euo pipefail

# Layers to save (embed_proteomes_*.py --layers): depths as a share of the transformer
# blocks, or block indices. 100% is written as "embeddings" (the last layer, as before);
# the others as embeddings_d25 / _d50 / _d75. Output goes to *_layers.h5 so the
# existing single-layer files (and the k-NN caches built from them) stay untouched.
LAYERS="25% 50% 75% 100%"

echo "========================================"
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-N/A}"
echo "Memory: ${SLURM_MEM_PER_NODE:-N/A} MB"
echo "========================================"

source /Volumes/pool-xenos/.venv/bin/activate

mkdir -p /Volumes/pool-xenos/logs /Volumes/pool-xenos/.hf_cache/transformers /Volumes/pool-xenos/.hf_cache/hub

# Keep HF cache on pool storage (avoid home quota issues)
export HF_HOME=/Volumes/pool-xenos/.hf_cache
export TRANSFORMERS_CACHE=/Volumes/pool-xenos/.hf_cache/transformers
export HF_HUB_CACHE=/Volumes/pool-xenos/.hf_cache/hub

MODEL_LOCAL=/Volumes/pool-xenos/models/SaProt_650M_AF2
MODEL_REMOTE=westlake-repl/SaProt_650M_AF2

if [[ -d "$MODEL_LOCAL" ]]; then
    # Prefer local model on offline compute nodes.
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    MODEL_ARG="$MODEL_LOCAL"
    echo "Model source: local ($MODEL_LOCAL)"
    echo "Offline mode: enabled"
else
    # Fallback to HF Hub (requires network on compute node).
    unset HF_HUB_OFFLINE || true
    unset TRANSFORMERS_OFFLINE || true
    MODEL_ARG="$MODEL_REMOTE"
    echo "Model source: remote ($MODEL_REMOTE)"
    echo "Offline mode: disabled"
    echo "Tip: prefetch once to local storage for offline runs:"
    echo "  huggingface-cli download $MODEL_REMOTE --local-dir $MODEL_LOCAL"
fi

cd /Volumes/pool-xenos
python scripts/embedding/embed_proteomes_saprot.py \
    --model "$MODEL_ARG" \
    --aa-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/ape_proteomes \
    --human-aa ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/human_proteome.fasta \
    --tdi-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/3di_fasta \
    --output ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_saprot_650m_layers.h5 \
    --layers ${LAYERS} \
    --precision fp32 \
    --max-tokens 16000 \
    --max-seq-len 2000

# For ~2x throughput on the H100 with negligible effect: swap --precision fp32 -> bf16

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
