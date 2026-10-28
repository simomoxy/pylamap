#!/bin/bash
#SBATCH --job-name=lamap_timing_r
#SBATCH --output=benchmark_logs/timing/r_%A_%a.out
#SBATCH --error=benchmark_logs/timing/r_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=120:00:00
#SBATCH --array=1-6

#------------------------------------------------------------------------------
# LAMAP timing benchmark — R baseline, full Cyprus, ALL 108 SITES.
#
# WHY THIS RERUN EXISTS
# ---------------------
# The published 78.7 h baseline was measured with --maxsites 15, which in the
# old harness both truncated Cyprus to 15 known sites AND set k=15. With only
# 15 sites loaded the per-cell k-nearest selection is vacuous — every cell gets
# the same 15 — which is not the algorithm (lamap.R:69 orders ALL loaded sites
# via orderSites() and takes the k nearest per pixel). --maxsites is now k
# only; --n-sites is the site-count knob and defaults to "all".
#
# The site count affects the two implementations asymmetrically. Going from 15
# to 108 loaded sites costs R ~2%: the 2^15-1 = 32,767-subset unionIndependent
# dominates its per-cell cost, so 93 additional pointDistance calls are
# negligible. The same change costs pyLAMAP ~21x, since the O(k) reduction
# removes the combinatorial term and leaves site count and LUT residency as the
# binding constraints. A configuration with few loaded sites therefore
# understates R's relative cost by roughly 20x, though both implementations run
# the same configuration.
#
# ARRAY TASKS
#   1-5   64 SNOW workers — five repeats, so the R row finally gets a mean +/-
#         sd (the published baseline is a single run with no error bar) and so
#         it matches the 64 cores the Numba row is given on this same node type.
#         n=5 matches --repeats 5 in run_timing_{jax,numba}.sh: every backend
#         reports the same n. Note these repeats measure MACHINE variance only
#         — Cyprus runs are deterministic, there is no seed and no run-to-run
#         difference in the output surface.
#   6     16 SNOW workers — bridges to the published 78.7 h number, which used
#         16. If this lands near 78.7 h it confirms that ONLY the site count
#         changed and nothing else drifted; that is the control.
#
# Each task is a separate node, so all four run concurrently: ~80 h wall, not
# ~320 h. Estimated 80.2 h per task, extrapolated from a measured 1.02x
# site-count ratio; the 120 h limit leaves ~40 h of headroom.
#
# Repeats MUST have distinct --output-name values: run_benchmark.R skips a
# config whose result JSON already exists, so identical names would make tasks
# 2 and 3 exit immediately without measuring anything.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/timing
#
# Usage:
#   sbatch benchmark/slurm/run_timing_r.sh
#   sbatch --array=1 benchmark/slurm/run_timing_r.sh      # single repeat
#------------------------------------------------------------------------------

# Reported configuration — must match the JAX and Numba timing scripts.
DATA_TYPE="cyprus"
# Which grid the reported number is measured on. All three timing scripts must
# name the same grid, or their wall-clocks are not comparable and the speedup
# ratios between them are meaningless.
GRID="${GRID:-bottom_left}"
HEIGHT=2424
WIDTH=2025
MAXSITES=15        # k: nearest sites per cell
N_SITES=0          # 0 = load ALL 108 sites (the algorithm as specified)
WEIGHTFUN="none"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/timing}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/timing}"

case $SLURM_ARRAY_TASK_ID in
    1) WORKERS=64; REP="rep1" ;;
    2) WORKERS=64; REP="rep2" ;;
    3) WORKERS=64; REP="rep3" ;;
    4) WORKERS=64; REP="rep4" ;;
    5) WORKERS=64; REP="rep5" ;;
    6) WORKERS=16; REP="bridge16" ;;   # control vs the published 78.7 h
    *) echo "Unknown array task: $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac

OUTPUT_NAME="cyprus_${HEIGHT}x${WIDTH}_sitesall_k${MAXSITES}_w${WORKERS}_${REP}"

echo "========================================"
echo "LAMAP Timing Benchmark — R (all 108 sites)"
echo "========================================"
echo "Job ID:   $SLURM_JOB_ID  (array task $SLURM_ARRAY_TASK_ID)"
echo "Node:     $SLURM_NODELIST"
echo "CPUs:     $SLURM_CPUS_PER_TASK"
echo "Workers:  $WORKERS SNOW workers"
echo "Config:   $DATA_TYPE ${HEIGHT}x${WIDTH}, k=$MAXSITES, sites=ALL"
echo "Output:   $OUTPUT_NAME"
echo "Started:  $(date)"
echo "========================================"
echo ""

mkdir -p "$RESULTS_DIR/r" "$SCRATCH_DIR"

# NOTE: deliberately no `set -e`. The trailer below inspects $? to report
# success/failure, which `set -e` would make unreachable — the job would die at
# the failing Rscript call and never print why, after burning up to 120 h.
cd "$PROJECT_DIR" || exit 1

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR"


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
    echo "Check the log for 'Found 108 unique site IDs in region, loading 108'"
    echo "— if it says 'loading 15' the site-count fix did not take effect."
else
    echo "RESULT: R timing ($OUTPUT_NAME) FAILED (exit code $EXIT_CODE)"
fi
echo "========================================"

exit $EXIT_CODE
