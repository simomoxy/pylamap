#!/usr/bin/env bash
#------------------------------------------------------------------------------
# Full-resolution Cyprus run, the surface and runtime of the whole-island figure.
#
# Distinct from the runtime comparison, which uses the 2424x2025 study window
# because that is the largest extent all three implementations can run. This
# script computes the whole island at full resolution on a single machine.
#
#   grid         nasadem/bronze_age_multiband_5band.tif (--grid full), 4847 x 8101, 5 bands
#   cells        39,265,547   (8.0x the study window)
#   sites        576          (all Bronze Age sites on the island; the window holds 105)
#   maxsites     15           <- k, nearest known sites per cell
#   weightfun    none
#   interpolate  False
#
# SCOPE: --full-run times raster load + ECDF/LUT build + compute + write TIF,
# matching the window runs and R's parLamap. The kernel-only figure is recorded in
# the same JSON under "jax". At this raster size the two differ by ~3% (the
# fixed I/O cost is small relative to 39.3M cells of compute), unlike on small
# tiles where it dominates; report the full-run figure and state the scope.
#
# WHY --chunk-cells: the kernel's peak intermediate is the (cells x sites)
# distance tensor. At 39.3M x 108 x 4 B that is 17 GB in one call, so the
# kernel timing is chunked here. The window runs keep --chunk-cells 0 (a single
# call) and must not adopt this setting — chunking adds a host transfer per
# chunk and is a slightly different measurement. par_lamap_jax, which the
# --full-run path uses, chunks internally at 200k regardless.
#
# The same script runs on a laptop CPU and on a GPU node; JAX picks the backend
# and the result JSON records it as "jax_backend", so the two runs are
# distinguishable after the fact. For the GPU run under SLURM use
# benchmark/slurm/run_full_island.sh, which requests the GPU and loads modules.
#
# Usage:
#   benchmark/scripts/run_full_island.sh
#   REPEATS=1 benchmark/scripts/run_full_island.sh          # quick single pass
#   MAXSITES=25 benchmark/scripts/run_full_island.sh
#   DATA_DIR=/path/to/cyprus benchmark/scripts/run_full_island.sh
#------------------------------------------------------------------------------

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR" || exit 1

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data/cyprus}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/results/benchmark/full_island}"

# Fewer repeats than the window runs: each pass re-reads 1.6 GB and rewrites the
# output TIF, so the run is minutes, not seconds. Three is enough for a
# mean +/- sd on a caption number.
REPEATS="${REPEATS:-3}"

MAXSITES="${MAXSITES:-15}"     # k — must match whatever the caption states
WEIGHTFUN="${WEIGHTFUN:-none}"
CHUNK="${CHUNK:-200000}"       # see WHY --chunk-cells above

if [ ! -x "$PYTHON" ]; then
    echo "ERROR: interpreter not found: $PYTHON  (set PYTHON=...)" >&2
    exit 1
fi

GRID="${GRID:-full}"
RASTER="$DATA_DIR/multiband/nasadem/bronze_age_multiband_5band.tif"
if [ ! -f "$RASTER" ]; then
    echo "ERROR: full-island raster not found: $RASTER" >&2
    echo "This run needs the whole-island grid, not the bottom-left window." >&2
    echo "Set DATA_DIR=... to the Cyprus inputs (README, Data)." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "=============================================================="
echo "Cyprus full-resolution run"
echo "=============================================================="
echo "  python    $PYTHON"
echo "  raster    $RASTER"
echo "  output    $OUTPUT_DIR"
echo "  config    grid=$GRID, maxsites=$MAXSITES, weightfun=$WEIGHTFUN"
echo "  repeats   $REPEATS warm runs after 1 cold run"
echo "  chunk     $CHUNK cells (kernel timing only)"
echo "=============================================================="
echo ""

# --height/--width 0 mean "whole grid", so this does not need to know that the
# raster happens to be 4847x8101 — if the grid is ever regenerated at a
# different resolution the script still runs the whole thing.
"$PYTHON" benchmark/scripts/run_benchmark_jax.py \
    --data-type cyprus --data-dir "$DATA_DIR" --grid "$GRID" \
    --height 0 --width 0 \
    --maxsites "$MAXSITES" --weightfun "$WEIGHTFUN" \
    --chunk-cells "$CHUNK" \
    --no-numba --full-run \
    --repeats "$REPEATS" --output "$OUTPUT_DIR"
RC=$?

echo ""
if [ $RC -eq 0 ]; then
    echo "RESULT: full-island run completed"
    echo "Caption number: \"jax_fullrun.runtime_mean\" in the result JSON under"
    echo "  $OUTPUT_DIR"
    echo "Report it with the backend (jax_backend), k=$MAXSITES and the grid"
    echo "size, and state that the scope is load + build + compute + write."
else
    echo "RESULT: FAILED (exit $RC)"
    echo "If this was an out-of-memory kill, lower CHUNK (e.g. CHUNK=50000)."
fi
exit $RC
