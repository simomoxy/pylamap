#!/bin/bash
#SBATCH --job-name=lamap_memory_jax
#SBATCH --output=benchmark_logs/memory/memory_jax_%A_%a.out
#SBATCH --error=benchmark_logs/memory/memory_jax_%A_%a.err
#SBATCH --partition=ampere_gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=1-2

#------------------------------------------------------------------------------
# Peak memory of one LAMAP surface vs raster size, band count and k — JAX on
# one A100. Same grid and inputs as run_memory.sh; adds the size of the
# integer lookup tables built (lut_mb, with the widest integer range that
# sets their width) and the device peak (peak_bytes_in_use).
#
# The kernel runs in chunks of PYLAMAP_JAX_CHUNK cells (library default
# 200,000, the setting users get); the device peak depends on it, and it is
# recorded per row.
#
# ARRAY LAYOUT
#   1  cyprus bronze_age (the k-sweep's 105 sites)
#   2  sagalassos roman_imperial
#
# Usage:
#   mkdir -p benchmark_logs/memory
#   sbatch benchmark/slurm/run_memory_jax.sh
#   sbatch --export=ALL,PYLAMAP_JAX_CHUNK=0 benchmark/slurm/run_memory_jax.sh
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/memory}"
SIZES="${SIZES:-250x250 500x500 1000x1000 2000x2000 full}"
BANDS="${BANDS:-1 3 5 8 12}"
K_VALUES="${K_VALUES:-15 0}"
export PYLAMAP_JAX_CHUNK="${PYLAMAP_JAX_CHUNK:-200000}"

TASKS=("cyprus bronze_age" "sagalassos roman_imperial")
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
read -r DATASET PERIOD <<< "${TASKS[$((TASK - 1))]}"
# A non-default chunk gets its own folder so the default rows are kept.
OUT="$RESULTS_DIR"
[ "$PYLAMAP_JAX_CHUNK" != "200000" ] && OUT="$RESULTS_DIR/chunk$PYLAMAP_JAX_CHUNK"

echo "========================================"
echo "LAMAP memory profile — jax, $DATASET $PERIOD"
echo "========================================"
echo "Job ID:  $SLURM_JOB_ID  (array task $TASK)"
echo "Node:    $SLURM_NODELIST"
echo "Chunk:   $PYLAMAP_JAX_CHUNK cells (0 = one call)"
echo "Output:  $OUT"
echo "Started: $(date)"
echo ""

cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:  %H' 2>/dev/null
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: no nvidia-smi on $(hostname) — this job is not on a GPU node."
    exit 1
fi

module purge
module load rasterio/1.4.3-foss-2024a \
            scikit-image/0.25.0-foss-2024a \
            scikit-learn/1.6.1-gfbf-2024a \
    || { echo "ERROR: could not load the foss-2024a science modules."; exit 1; }
JAX_MODULE="${JAX_MODULE:-jax/0.6.2-gfbf-2024a-CUDA-12.6.0}"
module load "$JAX_MODULE" \
    || { echo "ERROR: could not load '$JAX_MODULE'."; exit 1; }
echo "JAX:    $(python -c 'import jax; print(jax.__version__, jax.default_backend())' 2>&1 | tail -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo ""

python benchmark/scripts/profile_memory.py \
    --backend  jax        \
    --dataset  "$DATASET" \
    --period   "$PERIOD"  \
    --data-dir "$DATA_ROOT" \
    --sizes    $SIZES     \
    --bands    $BANDS     \
    --k-values $K_VALUES  \
    --output   "$OUT"
EXIT_CODE=$?

echo ""
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
