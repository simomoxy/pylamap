#!/bin/bash
#SBATCH --job-name=lamap_memory
#SBATCH --output=benchmark_logs/memory/memory_%A_%a.out
#SBATCH --error=benchmark_logs/memory/memory_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=1-2

#------------------------------------------------------------------------------
# Peak memory of one LAMAP surface vs raster size, band count and k — Numba.
# Companion to run_memory_jax.sh (A100). benchmark/scripts/profile_memory.py
# runs every configuration in its own process and records its high-water
# resident set, after a warm-up surface that compiles the kernels.
#
# ARRAY LAYOUT
#   1  cyprus bronze_age           (2424x2025 grid, 3.15 M land cells; the
#                                  k-sweep's 105 sites, 33,059 samples)
#   2  sagalassos roman_imperial   (2668x1340 grid; sizes clip to the grid)
#
# GRID PER TASK
#   sizes 250x250 500x500 1000x1000 2000x2000 full (centred windows, sites
#   kept with true distances), bands 1 3 5 8 12 (terrain 5, then Landsat
#   SR_B1..B7 x10000), k 15 and all sites: 50 surfaces, the largest ~1 min.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/memory
#
# Usage:
#   sbatch benchmark/slurm/run_memory.sh
#   sbatch --array=1 --export=ALL,BANDS="5 12" benchmark/slurm/run_memory.sh
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/memory}"
SIZES="${SIZES:-250x250 500x500 1000x1000 2000x2000 full}"
BANDS="${BANDS:-1 3 5 8 12}"
K_VALUES="${K_VALUES:-15 0}"
WORKERS=16

TASKS=("cyprus bronze_age" "sagalassos roman_imperial")
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
read -r DATASET PERIOD <<< "${TASKS[$((TASK - 1))]}"

echo "========================================"
echo "LAMAP memory profile — numba, $DATASET $PERIOD"
echo "========================================"
echo "Job ID:  $SLURM_JOB_ID  (array task $TASK)"
echo "Node:    $SLURM_NODELIST"
echo "Sizes:   $SIZES"
echo "Bands:   $BANDS"
echo "k:       $K_VALUES"
echo "Started: $(date)"
echo ""

cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:  %H' 2>/dev/null
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${TASK}"
mkdir -p "$NUMBA_CACHE_DIR"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$WORKERS

module purge
module load numba/0.62.0-foss-2025a \
            Pillow/11.3.0-GCCcore-14.2.0 \
            scikit-image/0.25.0-foss-2025a \
            rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
    || { echo "ERROR: could not load the foss-2025a modules."; exit 1; }

python benchmark/scripts/profile_memory.py \
    --backend  numba      \
    --dataset  "$DATASET" \
    --period   "$PERIOD"  \
    --data-dir "$DATA_ROOT" \
    --sizes    $SIZES     \
    --bands    $BANDS     \
    --k-values $K_VALUES  \
    --workers  "$WORKERS" \
    --output   "$RESULTS_DIR"
EXIT_CODE=$?

echo ""
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
