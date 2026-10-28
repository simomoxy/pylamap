#!/bin/bash
#SBATCH --job-name=lamap_ksweep_jax
#SBATCH --output=benchmark_logs/ksweep/ksweep_jax_%j.out
#SBATCH --error=benchmark_logs/ksweep/ksweep_jax_%j.err
#SBATCH --partition=ampere_gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00

#------------------------------------------------------------------------------
# Runtime vs neighbourhood size k — JAX on one A100, full raster.
#
# Companion to run_ksweep.sh (Numba and R on zen5_mpi). Same grid, same sites,
# same k values, reported as seconds per land cell. Each run records two
# scopes in one JSON: "jax" is the compiled kernel over the land cells, and
# "jax_fullrun" is par_lamap_jax end to end (raster load + LUT build + kernel +
# TIF write), the scope run_benchmark_numba.py times. The CSV carries the scope
# named by TIMING_SCOPE. k = 105 is every
# site in the bottom_left labels, R's default maxsites=NULL; R itself is estimated at that k by
# benchmark/scripts/estimate_r_k.py, not run.
#
# CHUNK_CELLS = 0 evaluates the 3.15 M land cells in one call; each chunk
# otherwise adds a device-to-host copy inside the timer. The largest
# intermediate is the (cells x sites) float32 distance tensor, 3.15 M x 105 x
# 4 B = 1.3 GB, within one A100. PYLAMAP_JAX_CHUNK is set to the same value so
# the end-to-end scope is chunked identically (par_lamap_jax defaults to 200k).
#
# The end-to-end run writes its surface to <output>/jax/*_jax_fullrun.tif, for
# a cell-by-cell check against the Numba surface at the same k
# (benchmark/scripts/compare_surfaces.py).
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/ksweep
#
# Usage:
#   sbatch benchmark/slurm/run_ksweep_jax.sh
#   sbatch --export=ALL,K_VALUES=105 benchmark/slurm/run_ksweep_jax.sh
#   sbatch --export=ALL,CHUNK_CELLS=500000 benchmark/slurm/run_ksweep_jax.sh
#   sbatch --export=ALL,JAX_MODULE=jax/<version> benchmark/slurm/run_ksweep_jax.sh
#------------------------------------------------------------------------------

DATA_TYPE="cyprus"
HEIGHT=2424
WIDTH=2025
K_VALUES_DEFAULT="4 6 8 10 12 14 16 18 20 22 24 26 28 30 105"
K_VALUES="${K_VALUES:-$K_VALUES_DEFAULT}"
CHUNK_CELLS="${CHUNK_CELLS:-0}"
TIMING_SCOPE="${TIMING_SCOPE:-fullchain}"
REPEATS="${REPEATS:-3}"

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/benchmark/ksweep}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/ksweep}"

# A subset of k gets its own folder so the full sweep's CSV is not overwritten.
# Each scope/chunking gets its own folder so earlier sweeps are not overwritten.
OUT="$RESULTS_DIR/jax_${TIMING_SCOPE}_chunk${CHUNK_CELLS}"
if [ "$K_VALUES" != "$K_VALUES_DEFAULT" ]; then
    OUT="${OUT}_k$(echo $K_VALUES | tr ' ' '_')"
fi

echo "========================================"
echo "LAMAP k-sweep — JAX (GPU)"
echo "========================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURM_NODELIST"
echo "Tile:      $DATA_TYPE ${HEIGHT}x${WIDTH}, all sites"
echo "k:         $K_VALUES"
echo "Chunk:     $CHUNK_CELLS cells (0 = one call)"
echo "Scope:     $TIMING_SCOPE"
echo "Output:    $OUT"
echo "Started:   $(date)"
echo "========================================"
echo ""

mkdir -p "$OUT" "$SCRATCH_DIR"

# No `set -e`: the trailer inspects $? to report why a run failed.
cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:    %H' 2>/dev/null

export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
# A stray user-site numpy shadows the modules' numpy and breaks pandas.
export PYTHONNOUSERSITE=1
export PYLAMAP_JAX_CHUNK="$CHUNK_CELLS"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: no nvidia-smi on $(hostname) — this job is not on a GPU node."
    exit 1
fi

module purge
# Same stack as run_timing_jax.sh: the JAX path is numba-free end to end.
module load rasterio/1.4.3-foss-2024a \
            scikit-image/0.25.0-foss-2024a \
            scikit-learn/1.6.1-gfbf-2024a \
    || { echo "ERROR: could not load the foss-2024a science modules."; exit 1; }
JAX_MODULE="${JAX_MODULE:-jax/0.6.2-gfbf-2024a-CUDA-12.6.0}"
module load "$JAX_MODULE" \
    || { echo "ERROR: could not load '$JAX_MODULE'."; module --ignore_cache avail jax 2>&1 | tail -20; exit 1; }

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "Python: $(which python)"
echo "JAX:    $(python -c 'import jax; print(jax.__version__, jax.default_backend())' 2>&1 | tail -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo ""

python benchmark/scripts/run_ksweep.py \
    --backends     jax          \
    --data-type    "$DATA_TYPE" \
    --data-dir     "$DATA_DIR"  \
    --height       "$HEIGHT"    \
    --width        "$WIDTH"     \
    --k-values     $K_VALUES    \
    --chunk-cells  "$CHUNK_CELLS" \
    --timing-scope "$TIMING_SCOPE" \
    --repeats      "$REPEATS"   \
    --timeout      3600         \
    --output       "$OUT"
EXIT_CODE=$?

echo ""
echo "========================================"
echo "Finished: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "RESULT: k-sweep (jax, k=$K_VALUES) completed"
else
    echo "RESULT: k-sweep (jax, k=$K_VALUES) FAILED (exit code $EXIT_CODE)"
fi
echo "========================================"

exit $EXIT_CODE
