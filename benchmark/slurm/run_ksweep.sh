#!/bin/bash
#SBATCH --job-name=lamap_ksweep
#SBATCH --output=benchmark_logs/ksweep/ksweep_%A_%a.out
#SBATCH --error=benchmark_logs/ksweep/ksweep_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=120:00:00
#SBATCH --array=1-11

#------------------------------------------------------------------------------
# Runtime vs neighbourhood size k — R and Numba on the same node type.
#
# The claim under test is the exponent: R's inclusion-exclusion union costs
# O(2^k) per cell, the closed form 1 - prod(1 - p_j) costs O(k). Hardware and
# language scale T(k) by a constant; only the algorithm changes its slope on a
# log axis. Both backends therefore run on zen5_mpi (EPYC 9535) with the same
# 16-core allocation as the R runtime baseline (run_timing_r_w16.sh), so the
# remaining differences are language and algorithm, and only the algorithm can
# bend the curve.
#
# ARRAY LAYOUT
#   1        Numba, every k in NUMBA_K, full 2424x2025 raster, 16 threads,
#            3 warm repeats per k. k = 105 is all sites (R's default).
#   2-11     R, one k per task (R_K below), 16 SNOW workers, one run per k.
#            Separate allocations so the large-k runs do not serialize behind
#            each other; a sweep in one job would take the sum of all of them.
#
# SIZE PER BACKEND — compare seconds per land cell, not seconds
#   R:      100x100 tile from the top-right of the bottom_left grid, 9,766 land
#           cells, as a tile of the island (--all-sites): every cell selects
#           its k nearest from all 105 sites, so per-cell cost matches the
#           full surface.
#   Numba:  the full raster, 3,154,276 land cells (~35 s per surface at k=15
#           on 16 threads). On the tile it would take ~0.1 s and measure only
#           fixed costs, flat in k, hiding the O(k) slope.
#   run_ksweep.py writes land_cells and seconds_per_cell for every row; R's
#   time is kernel_seconds (parLamap alone, excluding SNOW start-up).
#
# SIZING (R)
#   Probe 13150185 measured 66.6 ms per land cell at k=15, 16 workers; the
#   full-surface runs then took 1.2-1.6x the probe's projection. Scaling by
#   2^(k-15) on 9,766 cells:
#       k=15   ~11-17 min
#       k=20   ~6-9 h
#       k=22   ~23-37 h
#   k=24 would be ~4x k=22 and exceed the walltime, so the grid stops at 22.
#   R at k = 105 (all sites) is estimated, not run: estimate_r_k.py.
#   For k <= 10 R's fixed cost (SNOW start-up, ~68 s at 16 workers, plus the
#   per-row shipping of the combination list) dominates, so its curve is flat
#   there; the slope is read from k >= 12.
#   Memory: prepCombinations(22) holds ~46 M integers per worker; 64G covers
#   16 workers with margin.
#
# A task that exceeds the walltime writes no result JSON; run_ksweep.py's own
# --timeout is set below the walltime so it records a DNF row instead.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/ksweep
#
# Usage:
#   sbatch benchmark/slurm/run_ksweep.sh
#   sbatch --array=1 benchmark/slurm/run_ksweep.sh        # Numba only
#   sbatch --array=1 --export=ALL,NUMBA_K=105 benchmark/slurm/run_ksweep.sh
#                                                         # Numba, all sites only
#   sbatch --array=2-6 benchmark/slurm/run_ksweep.sh      # R, small k only
#
# Merge afterwards (each task writes its own CSV):
#   python - <<'EOF'
#   import glob, pandas as pd
#   d = "results/benchmark/ksweep"
#   pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{d}/*/ksweep_results.csv"))) \
#     .sort_values(["backend", "k"]).to_csv(f"{d}/ksweep_merged.csv", index=False)
#   EOF
#------------------------------------------------------------------------------

DATA_TYPE="cyprus"
GRID="${GRID:-bottom_left}"
WORKERS=16
# 105 = every site in the bottom_left labels, i.e. R's default maxsites=NULL;
# both Python backends clamp k to the site count, so a larger k also runs all
# sites. Override to run a subset, e.g. --export=ALL,NUMBA_K=105; the output folder is then named
# after the k values so the full sweep's CSV is not overwritten.
NUMBA_K_DEFAULT="4 6 8 10 12 14 16 18 20 22 24 26 28 30 105"
NUMBA_K="${NUMBA_K:-$NUMBA_K_DEFAULT}"
R_K=(4 6 8 10 12 14 16 18 20 22)
TIMEOUT=$((118 * 3600))   # below the 120 h walltime, so a DNF is recorded

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/ksweep}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/ksweep}"

TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
if [ "$TASK" -eq 1 ]; then
    BACKEND="numba"
    K_VALUES="$NUMBA_K"
    HEIGHT=2424; WIDTH=2025
    if [ "$NUMBA_K" = "$NUMBA_K_DEFAULT" ]; then
        OUT="$RESULTS_DIR/numba"
    else
        OUT="$RESULTS_DIR/numba_k$(echo $NUMBA_K | tr ' ' '_')"
    fi
elif [ "$TASK" -ge 2 ] && [ "$TASK" -le $((${#R_K[@]} + 1)) ]; then
    BACKEND="r"
    K_VALUES="${R_K[$((TASK - 2))]}"
    HEIGHT=100; WIDTH=100
    OUT="$RESULTS_DIR/r_k${K_VALUES}"
else
    echo "Unknown array task: $TASK"; exit 1
fi

echo "========================================"
echo "LAMAP k-sweep — $BACKEND"
echo "========================================"
echo "Job ID:    $SLURM_JOB_ID  (array task $TASK)"
echo "Node:      $SLURM_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "CPUs:      $SLURM_CPUS_PER_TASK"
echo "CPU model: $(lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//')"
echo "Tile:      $DATA_TYPE $GRID ${HEIGHT}x${WIDTH}, all sites"
echo "k:         $K_VALUES"
echo "Output:    $OUT"
echo "Started:   $(date)"
echo "========================================"
echo ""

mkdir -p "$OUT" "$SCRATCH_DIR"

# No `set -e`: the trailer inspects $? to report why a run failed.
cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:    %H' 2>/dev/null

# src layout: pylamap lives under src/
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
# Per-task Numba cache: the on-disk cache is keyed on parlamap.py only and can
# serve a kernel compiled from superseded utils.py (see run_timing_numba.sh).
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${TASK}"
mkdir -p "$NUMBA_CACHE_DIR"
# A stray user-site numpy shadows the modules' numpy and breaks pandas.
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$WORKERS

module purge
# The Python stack is needed by both backends: run_ksweep.py is the driver.
module load numba/0.62.0-foss-2025a \
            Pillow/11.3.0-GCCcore-14.2.0 \
            scikit-image/0.25.0-foss-2025a \
            rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
    || { echo "ERROR: could not load the foss-2025a modules."; exit 1; }
if [ "$BACKEND" = "r" ]; then
    module load R/4.5.1-gfbf-2025a R-bundle-CRAN/2025.10-foss-2025a \
        || { echo "ERROR: could not load the R modules."; exit 1; }
    echo "R:      $(which Rscript)"
fi
echo "Python: $(which python)"
echo "numba:  $(python -c 'import numba; print(numba.__version__)' 2>&1 | tail -1)"
echo ""

python benchmark/scripts/run_ksweep.py \
    --backends     "$BACKEND"   \
    --data-type    "$DATA_TYPE" \
    --data-dir     "$DATA_DIR"  \
    --height       "$HEIGHT"    \
    --width        "$WIDTH"     \
    --k-values     $K_VALUES    \
    --workers      "$WORKERS"   \
    --repeats      3            \
    --timeout      "$TIMEOUT"   \
    --output       "$OUT"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: k-sweep ($BACKEND, k=$K_VALUES) completed"
else
    echo "RESULT: k-sweep ($BACKEND, k=$K_VALUES) FAILED (exit code $EXIT_CODE)"
fi
sstat -j "${SLURM_JOB_ID}.batch" --format=MaxRSS,MaxRSSNode 2>/dev/null || true
echo "========================================"

exit $EXIT_CODE
