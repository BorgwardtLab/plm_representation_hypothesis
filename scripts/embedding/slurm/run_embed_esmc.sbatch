#!/bin/bash
#SBATCH --job-name=esmc_embed
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
#SBATCH --output=/Volumes/pool-xenos/logs/esmc_embed_%A_%a.out
#SBATCH --error=/Volumes/pool-xenos/logs/esmc_embed_%A_%a.err

set -euo pipefail

# ============================================================================
# ESM C Embedding of Human + Great Ape Proteomes  (array job)
#   Task 0 -> esmc_300m (960-d)
#   Task 1 -> esmc_600m (1152-d)
# ============================================================================

# Map array index -> (model, output).
MODELS=(esmc_300m esmc_600m)
DIMS=(960 1152)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
DIM=${DIMS[$SLURM_ARRAY_TASK_ID]}
OUTPUT=${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/embeddings/proteome_embeddings_${MODEL}_layers.h5

# Layers to save (embed_proteomes_*.py --layers): depths as a share of the transformer
# blocks, or block indices. 100% is written as "embeddings" (the last layer, as before);
# the others as embeddings_d25 / _d50 / _d75. Output goes to *_layers.h5 so the
# existing single-layer files (and the k-NN caches built from them) stay untouched.
LAYERS="25% 50% 75% 100%"

echo "========================================"
echo "Job started: $(date)"
echo "Array job: ${SLURM_ARRAY_JOB_ID}, task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Model: ${MODEL} (${DIM}-d)"
echo "Output: ${OUTPUT}"
echo "========================================"

mkdir -p /Volumes/pool-xenos/logs \
         /Volumes/pool-xenos/.hf_cache/transformers \
         /Volumes/pool-xenos/.hf_cache/hub

# Keep HF downloads on pool storage (avoid home quota issues).
export HF_HOME=/Volumes/pool-xenos/.hf_cache
export TRANSFORMERS_CACHE=/Volumes/pool-xenos/.hf_cache/transformers
export HF_HUB_CACHE=/Volumes/pool-xenos/.hf_cache/hub

# The two tasks pull different repos into a shared cache; a tiny stagger avoids
# any first-run cache-init race between the concurrent downloads.
sleep $((SLURM_ARRAY_TASK_ID * 15))

# ESM C requires the `esm` package (EvolutionaryScale SDK: esm.models.esmc,
# esm.sdk.api), which is intentionally isolated in its own venv (it forces
# transformers<4.48.2 / torch pins that would clobber the shared .venv used by
# every other script). Do NOT source .venv here.
source /Volumes/pool-xenos/.venv-esm/bin/activate

python scripts/embedding/embed_proteomes_esmc.py \
    --model "${MODEL}" \
    --fasta-dir ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/ape_proteomes \
    --human-fasta ${PLM_DATA_ROOT:-/Volumes/pool-xenos/Data}/inputs/human_proteome.fasta \
    --output "${OUTPUT}" \
    --layers ${LAYERS} \
    --precision fp32 \
    --max-seq-len 2000

echo "========================================"
echo "Job finished: $(date)"
echo "========================================"
