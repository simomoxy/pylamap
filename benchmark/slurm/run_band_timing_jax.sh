#!/bin/bash
#SBATCH --job-name=lamap_bands_jax
#SBATCH --output=benchmark_logs/bands/bands_jax_%j.out
#SBATCH --error=benchmark_logs/bands/bands_jax_%j.err
#SBATCH --partition=ampere_gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00

#------------------------------------------------------------------------------
# Full Cyprus surface vs number of feature bands, JAX on one A100, in the
# k-sweep's timing scope (load + lookup tables + kernel + TIF write, warm
# repeats after one cold call, all land cells in one call as in
# run_ksweep_jax.sh). Same bands and sites as run_band_timing.sh.
#
# Usage:
#   mkdir -p benchmark_logs/bands
#   sbatch benchmark/slurm/run_band_timing_jax.sh
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/bands}"
BANDS="${BANDS:-1 3 5 8 12}"
K_VALUES="${K_VALUES:-15 0}"
REPEATS="${REPEATS:-3}"
export PYLAMAP_JAX_CHUNK="${PYLAMAP_JAX_CHUNK:-0}"

echo "LAMAP band timing — jax   Job $SLURM_JOB_ID on $SLURM_NODELIST   $(date)"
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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python benchmark/scripts/time_bands.py \
    --backend  jax         \
    --data-dir "$DATA_ROOT" \
    --bands    $BANDS      \
    --k-values $K_VALUES   \
    --repeats  "$REPEATS"  \
    --output   "$RESULTS_DIR"
EXIT_CODE=$?
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
