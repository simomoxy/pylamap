#!/bin/bash
#SBATCH --job-name=lamap_bands
#SBATCH --output=benchmark_logs/bands/bands_%j.out
#SBATCH --error=benchmark_logs/bands/bands_%j.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

#------------------------------------------------------------------------------
# Full Cyprus surface vs number of feature bands, Numba on 16 cores, in the
# k-sweep's timing scope (load + lookup tables + kernel + TIF write, warm
# repeats after one cold call). Bands: the five terrain bands, then the seven
# Landsat 8/9 surface-reflectance bands; Bronze Age sites (the k-sweep's 105).
#
# Usage:
#   mkdir -p benchmark_logs/bands
#   sbatch benchmark/slurm/run_band_timing.sh
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/bands}"
BANDS="${BANDS:-1 3 5 8 12}"
K_VALUES="${K_VALUES:-15 0}"
REPEATS="${REPEATS:-3}"
WORKERS=16

echo "LAMAP band timing — numba   Job $SLURM_JOB_ID on $SLURM_NODELIST   $(date)"
cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:  %H' 2>/dev/null
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}"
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

python benchmark/scripts/time_bands.py \
    --backend  numba       \
    --data-dir "$DATA_ROOT" \
    --bands    $BANDS      \
    --k-values $K_VALUES   \
    --repeats  "$REPEATS"  \
    --workers  "$WORKERS"  \
    --output   "$RESULTS_DIR"
EXIT_CODE=$?
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
