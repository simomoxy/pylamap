#!/bin/bash
#SBATCH --job-name=lamap_timing_jax
#SBATCH --output=benchmark_logs/timing/jax_%j.out
#SBATCH --error=benchmark_logs/timing/jax_%j.err
#SBATCH --partition=ampere_gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=02:00:00

#------------------------------------------------------------------------------
# LAMAP timing benchmark — JAX on GPU.
#
# Runs the SINGLE reported configuration (Cyprus, full 2424x2025 raster,
# maxsites=15) N times so the paper can report a mean and standard deviation
# instead of a single wall-clock number. The script separates:
#   cold_seconds  - first call, includes JIT compilation
#   runtime_*     - the N warm runs (mean/std/min/max, plus every raw run)
#
# --full-run additionally times par_lamap_jax end to end (raster load + LUT/ECDF
# build + compute + write TIF). THAT is the number the paper's table reports:
# it is the same scope as par_lamap_numba and as R's parLamap, so the speedups
# compare like with like. The kernel-only timing is kept in the same JSON under
# "jax" (vs "jax_fullrun") and is the right figure for sweeps that reuse a
# compiled function, but it is not comparable to R's wall clock.
#
# The GPU request lives in the #SBATCH directives above, so a plain
#   sbatch benchmark/slurm/run_timing_jax.sh
# lands on a GPU node. (This used to be array task 1 of run_timing_repeats.sh,
# where the GPU request had to be passed on the command line — omitting it put
# the job on a CPU node, where the CUDA jax module does not exist and Lmod
# then aborted the whole module load, surfacing as "No module named 'pandas'".)
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/timing
#
# Usage:
#   sbatch benchmark/slurm/run_timing_jax.sh
#   sbatch --export=ALL,REPEATS=20 benchmark/slurm/run_timing_jax.sh
#   sbatch --export=ALL,JAX_MODULE=jax/<version> benchmark/slurm/run_timing_jax.sh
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
echo "LAMAP Timing Benchmark — JAX (GPU)"
echo "========================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURM_NODELIST"
echo "CPUs:     $SLURM_CPUS_PER_TASK"
echo "Repeats:  $REPEATS warm runs (plus 1 cold run)"
echo "Config:   $DATA_TYPE ${HEIGHT}x${WIDTH}, maxsites=$MAXSITES"
echo "Started:  $(date)"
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
# there shadows the modules' numpy and breaks the module-provided pandas
# ("module compiled using NumPy 1.x cannot be run in NumPy 2.2.6").
export PYTHONNOUSERSITE=1

# The CUDA-enabled jax module only exists in the GPU nodes' architecture tree.
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: no nvidia-smi on $(hostname) — this job is not on a GPU node."
    echo "Check that partition '$SLURM_JOB_PARTITION' actually provides GPUs."
    exit 1
fi

module purge
# No numba module here: the JAX path is numba-free end to end. The LUT builder
# uses known_site_pcdfs_numpy (pure numpy, bit-for-bit identical to the numba
# version), so there is no second toolchain to reconcile with the CUDA jax
# module. Loaded separately from JAX_MODULE so a failure is attributable.
module load rasterio/1.4.3-foss-2024a \
            scikit-image/0.25.0-foss-2024a \
            scikit-learn/1.6.1-gfbf-2024a \
    || { echo "ERROR: could not load the foss-2024a science modules."; exit 1; }

JAX_MODULE="${JAX_MODULE:-jax/0.6.2-gfbf-2024a-CUDA-12.6.0}"
if ! module load "$JAX_MODULE"; then
    echo "ERROR: could not load '$JAX_MODULE' on $(hostname)."
    echo "Find the name available on THIS node and re-submit with it:"
    echo "  sbatch --export=ALL,JAX_MODULE=<name> benchmark/slurm/run_timing_jax.sh"
    echo "--- jax modules visible here ---"
    module --ignore_cache avail jax 2>&1 | tail -20
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$(nproc)}"

echo "Python: $(which python)"
echo "numpy:  $(python -c 'import numpy; print(numpy.__version__, numpy.__file__)' 2>&1 | tail -1)"
echo "JAX:    $(python -c 'import jax; print(jax.__version__, jax.default_backend())' 2>&1 | tail -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo ""

python benchmark/scripts/run_benchmark_jax.py \
    --data-type  "$DATA_TYPE"   \
    --grid       "$GRID"        \
    --data-dir   "$DATA_DIR"    \
    --height     "$HEIGHT"      \
    --width      "$WIDTH"       \
    --maxsites   "$MAXSITES"    \
    --weightfun  "$WEIGHTFUN"   \
    --repeats    "$REPEATS"     \
    --no-numba                  \
    --full-run                  \
    --output     "$RESULTS_DIR/jax"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: JAX timing completed successfully"
    echo "Timing fields in the result JSON: runtime_mean, runtime_std,"
    echo "runtime_min, runtime_max, n_repeats, runs_seconds, cold_seconds."
else
    echo "RESULT: JAX timing FAILED (exit code $EXIT_CODE)"
fi
echo "========================================"

exit $EXIT_CODE
