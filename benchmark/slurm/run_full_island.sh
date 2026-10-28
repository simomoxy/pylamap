#!/bin/bash
#SBATCH --job-name=lamap_full_island
#SBATCH --output=benchmark_logs/full_island/jax_%j.out
#SBATCH --error=benchmark_logs/full_island/jax_%j.err
#SBATCH --partition=ampere_gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00

#------------------------------------------------------------------------------
# Full-resolution Cyprus run — GPU half of the figure caption.
#
# The laptop half is benchmark/scripts/run_full_island.sh, run directly on the
# CPU. This is the same configuration on a GPU node, so the caption can state
# both numbers without either being an extrapolation.
#
#   grid      nasadem/bronze_age_multiband.tif, 4847 x 8101 = 39,265,547 cells
#   sites     108,  maxsites (k) = 15,  weightfun none, interpolate False
#
# --mem=64G rather than the timing job's 32G: the host holds the full float64
# raster (5 x 39.3M x 8 B = 1.6 GB) plus the quantised copy and the flattened
# feature/coordinate arrays, and par_lamap_jax reads it again on the full-run
# path. The GPU-side working set is bounded by the chunk, not by this.
#
# EXPECT THE GPU/CPU RATIO TO BE SMALLER THAN THE TABLE'S. At 39.3M cells the
# full-run scope is dominated by reading 1.6 GB and writing a 157 MB TIF, which
# no accelerator speeds up. That is not a defect in the measurement — it is the
# honest wall clock — but it does mean the caption should not invite a direct
# comparison against the table's speedup. The kernel-only figure in the same
# JSON ("jax" vs "jax_fullrun") is where the GPU actually shows.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/full_island
#
# Usage:
#   sbatch benchmark/slurm/run_full_island.sh
#   sbatch --export=ALL,REPEATS=1 benchmark/slurm/run_full_island.sh
#   sbatch --export=ALL,JAX_MODULE=jax/<version> benchmark/slurm/run_full_island.sh
#------------------------------------------------------------------------------

REPEATS="${REPEATS:-3}"        # matches the CPU run; each pass is minutes
MAXSITES="${MAXSITES:-15}"     # k — must match the CPU run and the caption
WEIGHTFUN="${WEIGHTFUN:-none}"
CHUNK="${CHUNK:-200000}"       # kernel-timing chunk; see the CPU script
GRID="${GRID:-full}"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/full_island}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/full_island}"

echo "========================================"
echo "Cyprus full-resolution run — JAX (GPU)"
echo "========================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURM_NODELIST"
echo "CPUs:     $SLURM_CPUS_PER_TASK"
echo "Repeats:  $REPEATS warm runs (plus 1 cold run)"
echo "Config:   grid=$GRID (extent read from the raster), maxsites=$MAXSITES, weightfun=$WEIGHTFUN"
echo "Started:  $(date)"
echo "========================================"
echo ""

mkdir -p "$RESULTS_DIR" "$SCRATCH_DIR"

# NOTE: deliberately no `set -e`. The trailer below inspects $? to report
# success/failure, which `set -e` would make unreachable.
cd "$PROJECT_DIR" || exit 1

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR"


# Ignore ~/.local/lib/python3.12/site-packages: a stray user-site numpy there
# shadows the modules' numpy and breaks the module-provided pandas.
export PYTHONNOUSERSITE=1

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: no nvidia-smi on $(hostname) — this job is not on a GPU node."
    echo "Check that partition '$SLURM_JOB_PARTITION' actually provides GPUs."
    exit 1
fi

module purge
module load rasterio/1.4.3-foss-2024a \
            scikit-image/0.25.0-foss-2024a \
            scikit-learn/1.6.1-gfbf-2024a \
    || { echo "ERROR: could not load the foss-2024a science modules."; exit 1; }

JAX_MODULE="${JAX_MODULE:-jax/0.6.2-gfbf-2024a-CUDA-12.6.0}"
if ! module load "$JAX_MODULE"; then
    echo "ERROR: could not load '$JAX_MODULE' on $(hostname)."
    echo "Find the name available on THIS node and re-submit with it:"
    echo "  sbatch --export=ALL,JAX_MODULE=<name> benchmark/slurm/run_full_island.sh"
    echo "--- jax modules visible here ---"
    module --ignore_cache avail jax 2>&1 | tail -20
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$(nproc)}"

echo "Python: $(which python)"
echo "numpy:  $(python -c 'import numpy; print(numpy.__version__)' 2>&1 | tail -1)"
echo "JAX:    $(python -c 'import jax; print(jax.__version__, jax.default_backend())' 2>&1 | tail -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo ""

# --height/--width 0 mean "whole grid" — no need to hardcode 4847x8101 here.
python benchmark/scripts/run_benchmark_jax.py \
    --data-type   cyprus      \
    --data-dir    "$DATA_DIR" \
    --grid        "$GRID"      \
    --height      0           \
    --width       0           \
    --maxsites    "$MAXSITES" \
    --weightfun   "$WEIGHTFUN" \
    --chunk-cells "$CHUNK"    \
    --repeats     "$REPEATS"  \
    --no-numba                \
    --full-run                \
    --output      "$RESULTS_DIR"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: full-island run completed successfully"
    echo "Caption number: jax_fullrun.runtime_mean in the result JSON under"
    echo "  $RESULTS_DIR"
    echo "jax_backend in the same JSON records that this was the GPU run."
else
    echo "RESULT: full-island run FAILED (exit code $EXIT_CODE)"
    echo "If this was an OOM, lower the chunk:"
    echo "  sbatch --export=ALL,CHUNK=50000 benchmark/slurm/run_full_island.sh"
fi
echo "========================================"

exit $EXIT_CODE
