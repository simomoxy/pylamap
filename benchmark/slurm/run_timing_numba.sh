#!/bin/bash
#SBATCH --job-name=lamap_timing_numba
#SBATCH --output=benchmark_logs/timing/numba_%j.out
#SBATCH --error=benchmark_logs/timing/numba_%j.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=04:00:00

#------------------------------------------------------------------------------
# LAMAP timing benchmark — Numba on CPU.
#
# Runs the SINGLE reported configuration (Cyprus, full 2424x2025 raster,
# maxsites=15) N times so the paper can report a mean and standard deviation
# instead of a single wall-clock number. The script separates:
#   cold_seconds  - first call, includes JIT compilation
#   runtime_*     - the N warm runs (mean/std/min/max, plus every raw run)
#
# PARTITION: pinned to zen5_mpi / 64 cpus to MATCH THE R BASELINE. The 78.7 h
# R run the paper's speedups are computed against was measured on zen5_mpi with
# --cpus-per-task=64 (see run_timing_r.sh), as was the original Numba HPC
# number. zen5_mpi is 2x 64-core EPYC 9535 (Turin); zen4 is 2x 32-core EPYC
# 9384X (Genoa-X), so running here on zen4 would change the hardware under a
# ratio whose denominator is Turin. The log echoes the CPU model below so the
# paper's hardware column can be checked against what actually ran.
#
# The 200 Gbps NDR-IB on zen5_mpi is irrelevant to this single-node threaded
# job; the partition is chosen purely to match the baseline.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/timing
#
# Usage:
#   sbatch benchmark/slurm/run_timing_numba.sh
#   sbatch --export=ALL,REPEATS=20 benchmark/slurm/run_timing_numba.sh
#
# PROJECT_DIR, DATA_DIR, RESULTS_DIR and SCRATCH_DIR can be overridden the
# same way.
#------------------------------------------------------------------------------

REPEATS="${REPEATS:-5}"   # matches the 5 R repeats; all backends use n=5

# Reported configuration — must match the paper's table.
DATA_TYPE="cyprus"
# Which grid the reported number is measured on. All three timing scripts must
# name the same grid, or their wall-clocks are not comparable and the speedup
# ratios between them are meaningless.
GRID="${GRID:-bottom_left}"
HEIGHT=2424
WIDTH=2025
MAXSITES=15
WEIGHTFUN="none"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/timing}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/timing}"

echo "========================================"
echo "LAMAP Timing Benchmark — Numba (CPU)"
echo "========================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURM_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "CPUs:      $SLURM_CPUS_PER_TASK"
echo "CPU model: $(lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//')"
echo "Repeats:   $REPEATS warm runs (plus 1 cold run)"
echo "Config:    $DATA_TYPE ${HEIGHT}x${WIDTH}, maxsites=$MAXSITES"
echo "Started:   $(date)"
echo "========================================"
echo ""

mkdir -p "$RESULTS_DIR" "$SCRATCH_DIR"

# NOTE: deliberately no `set -e`. The trailer below inspects $? to report
# success/failure, which `set -e` would make unreachable — the script would die
# at the failing python call and never print why.
cd "$PROJECT_DIR" || exit 1

# src layout: pylamap lives under src/
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR"


# Ignore ~/.local/lib/python3.12/site-packages. A stray user-site numpy 2.2.6
# there shadows the modules' numpy and breaks the module-provided pandas.
export PYTHONNOUSERSITE=1

module purge
# No jax module here: since pylamap/__init__.py resolves BOTH backends lazily,
# `import pylamap.parlamap` no longer drags jax in. An eager jax import used to
# kill this job with "ModuleNotFoundError: No module named 'jax'".
module load numba/0.62.0-foss-2025a \
            Pillow/11.3.0-GCCcore-14.2.0 \
            scikit-image/0.25.0-foss-2025a \
            rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
    || { echo "ERROR: could not load the foss-2025a modules."; exit 1; }

# SLURM_CPUS_PER_TASK is unset unless --cpus-per-task is in effect, and an empty
# OMP_NUM_THREADS aborts libgomp ("Invalid value for environment variable").
N_WORKERS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS=$N_WORKERS

echo "Python: $(which python)"
echo "numpy:  $(python -c 'import numpy; print(numpy.__version__, numpy.__file__)' 2>&1 | tail -1)"
echo "numba:  $(python -c 'import numba; print(numba.__version__)' 2>&1 | tail -1)"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo ""

python benchmark/scripts/run_benchmark_numba.py \
    --data-type  "$DATA_TYPE"   \
    --grid       "$GRID"        \
    --data-dir   "$DATA_DIR"    \
    --height     "$HEIGHT"      \
    --width      "$WIDTH"       \
    --maxsites   "$MAXSITES"    \
    --workers    "$N_WORKERS"   \
    --weightfun  "$WEIGHTFUN"   \
    --repeats    "$REPEATS"     \
    --force                     \
    --output     "$RESULTS_DIR/numba"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: Numba timing completed successfully"
    echo "Timing fields in the result JSON: runtime_mean, runtime_std,"
    echo "runtime_min, runtime_max, n_repeats, runs_seconds, cold_seconds."
else
    echo "RESULT: Numba timing FAILED (exit code $EXIT_CODE)"
fi
echo "========================================"

exit $EXIT_CODE
