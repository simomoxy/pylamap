#!/bin/bash
#SBATCH --job-name=lamap_timing_r16
#SBATCH --output=benchmark_logs/timing/r16_%A_%a.out
#SBATCH --error=benchmark_logs/timing/r16_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=90:00:00
#SBATCH --array=1-5

#------------------------------------------------------------------------------
# LAMAP timing benchmark — R at 16 SNOW workers, full Cyprus, all sites, k=15.
#
# WHY 16 WORKERS
# --------------
# Walltime probe 13150185 (probe_timing_r.sh, zen5_mpi, EPYC 9535) measured
# R's per-land-cell cost on the same configuration at three worker counts:
#
#   workers   ms / land cell   setup (s)   projected full grid
#        16             66.6          68               58.4 h
#        32            105.3         204               92.3 h
#        64            107.1         461               94.0 h
#
# 16 workers is R's fastest setting; 64 is 1.6x slower. Reporting R only at 64
# workers would compare the Python backends against a degraded R baseline and
# inflate every speedup by that factor. These five repeats give R's fastest
# setting the same n=5 as the JAX, Numba and 64-worker R rows.
#
# Setup cost rising with worker count is consistent with parSapply shipping
# rasterdata, knownsite_pcdfs and the 32,767 combination matrices to every
# worker on every row, so communication grows with workers while per-cell
# compute does not shrink past 16.
#
# RESOURCES
#   --cpus-per-task=16  one core per SNOW worker. The SNOW master shares these
#                       cores; the probe ran with 64 allocated, so compare
#                       against it with that in mind. To reproduce the probe's
#                       allocation exactly: sbatch --cpus-per-task=64 ...
#   --mem=32G           probe peak MaxRSS was 20 GB across its runs, the
#                       64-worker run included; 16 workers hold a quarter of
#                       the worker processes.
#   --time=90:00:00     1.5x the 58.4 h projection. A task killed at the limit
#                       writes no result JSON, so the margin is deliberate.
#
# Each array task is a separate allocation, so all five run concurrently.
#
# Repeats MUST have distinct --output-name values: run_benchmark.R skips a
# config whose result JSON already exists. The names below do not collide with
# run_timing_r.sh (w64_rep*, w16_bridge16).
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/timing
#
# Usage:
#   sbatch benchmark/slurm/run_timing_r_w16.sh
#   sbatch --array=1 benchmark/slurm/run_timing_r_w16.sh      # single repeat
#------------------------------------------------------------------------------

# Reported configuration — must match run_timing_r.sh and the JAX and Numba
# timing scripts.
DATA_TYPE="cyprus"
GRID="${GRID:-bottom_left}"
HEIGHT=2424
WIDTH=2025
MAXSITES=15        # k: nearest sites per cell
N_SITES=0          # 0 = load every site in the label raster
WEIGHTFUN="none"
WORKERS=16

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/timing}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/timing}"

case $SLURM_ARRAY_TASK_ID in
    [1-5]) REP="rep${SLURM_ARRAY_TASK_ID}" ;;
    *) echo "Unknown array task: $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac

OUTPUT_NAME="cyprus_${HEIGHT}x${WIDTH}_sitesall_k${MAXSITES}_w${WORKERS}_${REP}"

echo "========================================"
echo "LAMAP Timing Benchmark — R, 16 workers"
echo "========================================"
echo "Job ID:   $SLURM_JOB_ID  (array task $SLURM_ARRAY_TASK_ID)"
echo "Node:     $SLURM_NODELIST"
echo "CPUs:     $SLURM_CPUS_PER_TASK"
echo "Workers:  $WORKERS SNOW workers"
echo "Config:   $DATA_TYPE $GRID ${HEIGHT}x${WIDTH}, k=$MAXSITES, sites=ALL"
echo "Output:   $OUTPUT_NAME"
echo "Started:  $(date)"
echo "========================================"
echo ""

mkdir -p "$RESULTS_DIR/r" "$SCRATCH_DIR"

# No `set -e`: the trailer inspects $? to report why a run failed.
cd "$PROJECT_DIR" || exit 1

module purge
module load R/4.5.1-gfbf-2025a R-bundle-CRAN/2025.10-foss-2025a \
    || { echo "ERROR: could not load the R modules."; exit 1; }

echo "R: $(which Rscript)"
Rscript -e 'cat(R.version.string, "\n")' 2>&1 | tail -1
lscpu | grep -m1 'Model name' | sed 's/.*: *//'
echo ""

Rscript benchmark/R/run_benchmark.R \
    --data-type   "$DATA_TYPE"  \
    --grid        "$GRID"       \
    --data-dir    "$DATA_DIR"   \
    --height      "$HEIGHT"     \
    --width       "$WIDTH"      \
    --maxsites    "$MAXSITES"   \
    --n-sites     "$N_SITES"    \
    --workers     "$WORKERS"    \
    --weightfun   "$WEIGHTFUN"  \
    --output-name "$OUTPUT_NAME" \
    --output      "$RESULTS_DIR/r"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: R timing ($OUTPUT_NAME) completed successfully"
    echo "Check the log's 'Found N unique site IDs in region, loading M' line:"
    echo "N and M must be equal, or the run did not load every site."
else
    echo "RESULT: R timing ($OUTPUT_NAME) FAILED (exit code $EXIT_CODE)"
fi
sstat -j "${SLURM_JOB_ID}.batch" --format=MaxRSS,MaxRSSNode 2>/dev/null || true
echo "========================================"

exit $EXIT_CODE
