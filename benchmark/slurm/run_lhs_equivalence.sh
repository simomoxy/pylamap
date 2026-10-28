#!/bin/bash
#
# LHS Equivalence Test: R vs Numba vs JAX
#
# Four-phase pipeline. Phases 1-3 are mutually independent and are submitted
# unqueued, so a backend that cannot be scheduled does not hold up the others:
#   Phase 1 — CPU array (zen5_mpi):  R only, all configs (may OOM at high maxsites)
#   Phase 2 — CPU array (zen5_mpi):  Numba only, all configs
#   Phase 3 — GPU array (ampere_gpu): JAX, all configs
#   Phase 4 — CPU (zen5_mpi):        Summarise, after ALL of phases 1-3
#
# The backends need no ordering because each writes only its own cfgNNN_<backend>.tif
# and Phase 4 (--summarize-only) recomputes every pairwise comparison from whichever
# TIFs are on disk. The per-config JSON a phase writes is a running snapshot, not the
# result. Phase 4 must therefore depend on all three phases directly: with R reaching
# it only through Phase 2, the summary would fire on Numba's 30-minute walltime and
# emit a CSV with no r_vs_* columns.
#
# If one backend stalls in the queue, cancel Phase 4 and rerun the summary by hand
# once its TIFs appear — it is a pure aggregation and can be repeated at any time:
#   python benchmark/scripts/run_lhs_equivalence.py --summarize-only \
#     --n-configs <N> --seed <SEED> --design <DESIGN> --output <OUTPUT_DIR>
#
# Usage:
#   bash benchmark/slurm/run_lhs_equivalence.sh
#
# Override defaults via environment:
#   N_CONFIGS=32 WORKERS=8 HEIGHT=300 WIDTH=300 SEED=42 \
#     bash benchmark/slurm/run_lhs_equivalence.sh
#
# Skip JAX (CPU-only run, no GPU required):
#   SKIP_JAX=1 bash benchmark/slurm/run_lhs_equivalence.sh
#
# Submit only some phases (comma-separated from r, numba, jax, summary; default
# all). The summary then waits only for the phases submitted in this call, and
# reads whatever TIFs earlier runs left in OUTPUT_DIR. E.g. JAX alone, then a
# fresh summary over all backends:
#   PHASES=jax,summary bash benchmark/slurm/run_lhs_equivalence.sh
#   PHASES=jax,summary STEPS_METHOD=adaptive,quantile bash benchmark/slurm/run_lhs_equivalence.sh
#
# Integration-window sweep (steps_method in {std, quantile, adaptive}, 24 cells;
# N_CONFIGS rounds up to 48, two per cell). Writes to its own OUTPUT_DIR and
# SCRATCH_DIR, since its config_ids name different configs than the base design's:
#   DESIGN=steps bash benchmark/slurm/run_lhs_equivalence.sh
#
# Unweighted sweep (weightfun none, R's default; 4 cells, N_CONFIGS=32 is eight
# per cell). Its own OUTPUT_DIR and SCRATCH_DIR for the same reason:
#   DESIGN=unweighted bash benchmark/slurm/run_lhs_equivalence.sh
#
# Only some window rules of that design (comma-separated; default all). Setting
# STEPS_METHOD implies DESIGN=steps. config_ids keep the full design's meaning,
# so the array still spans all 48 and tasks of other rules exit in seconds; a
# later STEPS_METHOD=std run fills in the same design and directory:
#   STEPS_METHOD=adaptive,quantile bash benchmark/slurm/run_lhs_equivalence.sh
#------------------------------------------------------------------------------

set -euo pipefail

# ── HPC paths ─────────────────────────────────────────────────────────────────
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${PROJECT_DIR}/data/cyprus"
STEPS_METHOD="${STEPS_METHOD:-}"
if [ -n "$STEPS_METHOD" ]; then DESIGN="${DESIGN:-steps}"; else DESIGN="${DESIGN:-base}"; fi
# The base design keeps its original directories, so its existing TIFs and the
# R skip-if-done check below still refer to the same configs.
DESIGN_SUFFIX=""
[ "$DESIGN" != "base" ] && DESIGN_SUFFIX="_${DESIGN}"
OUTPUT_DIR="${PROJECT_DIR}/results/benchmark/lhs_equivalence${DESIGN_SUFFIX}"
SCRATCH_DIR="${PROJECT_DIR}/benchmark_logs/lhs_equivalence${DESIGN_SUFFIX}"

# ── Configuration (override via environment) ──────────────────────────────────
N_CONFIGS="${N_CONFIGS:-32}"
WORKERS="${WORKERS:-8}"
HEIGHT="${HEIGHT:-300}"
WIDTH="${WIDTH:-300}"
SEED="${SEED:-42}"
# Which Cyprus grid to crop. The feature count follows the raster, so no
# feature list changes with it.
GRID="${GRID:-bottom_left}"
SKIP_JAX="${SKIP_JAX:-0}"
PHASES="${PHASES:-r,numba,jax,summary}"
INCLUDE_IE="${INCLUDE_IE:-0}"   # set to 1 to also run IE-union backends for R-equivalence proof

# Checked here so a typo fails at submission rather than silently dropping a phase.
for ph in ${PHASES//,/ }; do
  case "$ph" in
    r|numba|jax|summary) ;;
    *) echo "Unknown phase '${ph}' in PHASES=${PHASES} (expected r, numba, jax, summary)" >&2; exit 1 ;;
  esac
done
want() { [[ ",${PHASES}," == *",$1,"* ]]; }
[ "$SKIP_JAX" = "1" ] && PHASES="$(echo ",${PHASES}," | sed 's/,jax,/,/; s/^,//; s/,$//')"
SUBMITTED=()   # job IDs the summary waits for

# ── Resource settings ─────────────────────────────────────────────────────────
CPU_PARTITION="zen4,zen5_mpi"
GPU_PARTITION="ampere_gpu"

# Phase 1 (R only): 8 SNOW workers — maxsites capped at 20 → worst case ~8h (interp=True).
# The request is 12h, not the former 72h: Slurm schedules on requested walltime, so a
# ceiling far above the work blocks the job whenever a maintenance reservation opens
# inside it (ReqNodeNotAvail), even with nodes free. 12h keeps 1.5x headroom over the
# worst-case config. Raise it only if the maxsites cap in run_lhs_equivalence.py rises,
# since R's per-cell cost is O(2^k).
P1_CPUS=$WORKERS; P1_MEM="96G"; P1_TIME="${P1_TIME:-12:00:00}"

# Phase 2 (Numba only): 8 CPUs OMP threads
P2_CPUS=$WORKERS; P2_MEM="32G"; P2_TIME="00:30:00"

# Phase 3 (JAX): 1 GPU + 8 CPUs
P3_CPUS=8; P3_MEM="16G"; P3_TIME="00:15:00"

# Phase 4 (summary): lightweight aggregation
P4_CPUS=1; P4_MEM="8G"; P4_TIME="00:15:00"

# run_lhs_equivalence.py enumerates the categorical cells exhaustively and
# rounds n_configs UP to a multiple of the cell count so the factorial stays
# balanced. Round the same way HERE: the array range is what decides which
# config_ids actually run, so an un-rounded range (e.g. 0-29 against a 32-config
# design) would drop the tail and unbalance the very design the rounding exists
# to protect. Must equal n_cells(design) in run_lhs_equivalence.py.
case "$DESIGN" in
  base)       N_CELLS=8  ;;
  steps)      N_CELLS=24 ;;
  unweighted) N_CELLS=4  ;;
  *) echo "Unknown DESIGN=${DESIGN} (expected base, steps or unweighted)" >&2; exit 1 ;;
esac

# Checked here so a typo fails at submission, not in every array task.
STEPS_FLAG=""
if [ -n "$STEPS_METHOD" ]; then
  for m in ${STEPS_METHOD//,/ }; do
    case "${DESIGN}:${m}" in
      base:std|unweighted:std|steps:std|steps:quantile|steps:adaptive) ;;
      *) echo "STEPS_METHOD=${m} is not a level of DESIGN=${DESIGN}" >&2; exit 1 ;;
    esac
  done
  STEPS_FLAG="--steps-methods ${STEPS_METHOD}"
fi
N_CONFIGS=$(( (N_CONFIGS + N_CELLS - 1) / N_CELLS * N_CELLS ))
ARRAY_RANGE="0-$((N_CONFIGS - 1))"

mkdir -p "$OUTPUT_DIR" "$SCRATCH_DIR"

echo "========================================================"
echo "LHS Equivalence Test: R vs Numba vs JAX"
echo "========================================================"
echo "  Design:    ${DESIGN}  (${N_CELLS} categorical cells)"
echo "  Steps:     ${STEPS_METHOD:-all levels}"
echo "  Configs:   ${N_CONFIGS}  (seed=${SEED})"
echo "  Crop:      ${HEIGHT}x${WIDTH}"
echo "  Workers:   ${WORKERS}"
echo "  Output:    ${OUTPUT_DIR}"
echo "  Phases:    ${PHASES}"
echo "  Include IE: ${INCLUDE_IE}"
echo "========================================================"
echo ""

# ── Phase 1: R array job ─────────────────────────────────────────────────────
cat > "${SCRATCH_DIR}/phase1_r.sbatch" << EOF
#!/bin/bash
#SBATCH --job-name=lhs_r
#SBATCH --output=${SCRATCH_DIR}/phase1_%A_%a.out
#SBATCH --error=${SCRATCH_DIR}/phase1_%A_%a.err
#SBATCH --partition=${CPU_PARTITION}
#SBATCH --array=${ARRAY_RANGE}%10
#SBATCH --cpus-per-task=${P1_CPUS}
#SBATCH --mem=${P1_MEM}
#SBATCH --time=${P1_TIME}

set -euo pipefail
module purge
module load numba/0.62.0-foss-2025a rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
            R/4.5.1-gfbf-2025a R-bundle-CRAN/2025.10-foss-2025a \
            scikit-image/0.25.0-foss-2025a 


export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}:\${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="\${TMPDIR:-/tmp}/numba_cache_\${SLURM_JOB_ID:-\$\$}_\${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "\$NUMBA_CACHE_DIR"

export OMP_NUM_THREADS=${WORKERS}

echo "Phase 1 R | Config \${SLURM_ARRAY_TASK_ID} | Node: \${SLURM_NODELIST}"

# Skip only if a previous run left a TIF that actually carries data. R killed
# mid-write, or OOM-ing at high maxsites, leaves a readable but all-sentinel
# raster; a bare -f test would then skip this config on every resubmit and every
# r_vs_* comparison would report NO_DATA with no indication why.
CID=\$(printf "%03d" \${SLURM_ARRAY_TASK_ID})
R_TIF="${OUTPUT_DIR}/cfg\${CID}_r.tif"
if [ -f "\$R_TIF" ] && python -c "
import sys, numpy as np, rasterio
try:
    with rasterio.open(sys.argv[1]) as s:
        a = s.read(1).astype('float64')
except Exception:
    sys.exit(1)
a[a < -1e35] = np.nan          # R background sentinel (~-3.4e38)
sys.exit(0 if np.isfinite(a).sum() >= 2 else 1)
" "\$R_TIF"; then
  echo "Config \${SLURM_ARRAY_TASK_ID} R already done — skipping"
  exit 0
fi
if [ -f "\$R_TIF" ]; then
  echo "Existing \$R_TIF holds no usable data — regenerating"
  rm -f "\$R_TIF"
fi

cd "${PROJECT_DIR}"

python benchmark/scripts/run_lhs_equivalence.py \\
  --config-id  \${SLURM_ARRAY_TASK_ID} \\
  --n-configs  ${N_CONFIGS} \\
  --height     ${HEIGHT} \\
  --width      ${WIDTH} \\
  --workers    ${WORKERS} \\
  --seed       ${SEED} \\
  --design     ${DESIGN} ${STEPS_FLAG} \\
  --data-dir   "${DATA_DIR}" \\
  --grid       "${GRID}" \\
  --output     "${OUTPUT_DIR}" \\
  --skip-numba \\
  --skip-jax

echo "Config \${SLURM_ARRAY_TASK_ID} R done: \$(date)"
EOF

JOB1="not submitted"
if want r; then
  echo "Submitting Phase 1 (R, ${N_CONFIGS} tasks)..."
  JOB1=$(sbatch --parsable "${SCRATCH_DIR}/phase1_r.sbatch")
  echo "  Job ID: ${JOB1}"
  SUBMITTED+=("$JOB1")
fi

# ── Phase 2: Numba array job ─────────────────────────────────────────────────
cat > "${SCRATCH_DIR}/phase2_numba.sbatch" << EOF
#!/bin/bash
#SBATCH --job-name=lhs_numba
#SBATCH --output=${SCRATCH_DIR}/phase2_%A_%a.out
#SBATCH --error=${SCRATCH_DIR}/phase2_%A_%a.err
#SBATCH --partition=${CPU_PARTITION}
#SBATCH --array=${ARRAY_RANGE}%10
#SBATCH --cpus-per-task=${P2_CPUS}
#SBATCH --mem=${P2_MEM}
#SBATCH --time=${P2_TIME}

set -euo pipefail
module purge
module load numba/0.62.0-foss-2025a rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
            scikit-image/0.25.0-foss-2025a 

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}:\${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="\${TMPDIR:-/tmp}/numba_cache_\${SLURM_JOB_ID:-\$\$}_\${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "\$NUMBA_CACHE_DIR"

export OMP_NUM_THREADS=${WORKERS}

echo "Phase 2 Numba | Config \${SLURM_ARRAY_TASK_ID} | Node: \${SLURM_NODELIST}"
cd "${PROJECT_DIR}"

IE_FLAG=""
[ "${INCLUDE_IE}" = "1" ] && IE_FLAG="--include-ie"

python benchmark/scripts/run_lhs_equivalence.py \\
  --config-id  \${SLURM_ARRAY_TASK_ID} \\
  --n-configs  ${N_CONFIGS} \\
  --height     ${HEIGHT} \\
  --width      ${WIDTH} \\
  --workers    ${WORKERS} \\
  --seed       ${SEED} \\
  --design     ${DESIGN} ${STEPS_FLAG} \\
  --data-dir   "${DATA_DIR}" \\
  --grid       "${GRID}" \\
  --output     "${OUTPUT_DIR}" \\
  --skip-r \\
  --skip-jax \${IE_FLAG}

echo "Config \${SLURM_ARRAY_TASK_ID} Numba done: \$(date)"
EOF

JOB2="not submitted"
if want numba; then
  echo "Submitting Phase 2 (Numba, ${N_CONFIGS} tasks, independent of R)..."
  JOB2=$(sbatch --parsable "${SCRATCH_DIR}/phase2_numba.sbatch")
  echo "  Job ID: ${JOB2}"
  SUBMITTED+=("$JOB2")
fi

# ── Phase 3: JAX GPU array job ────────────────────────────────────────────────
JOB3="not submitted"
if want jax; then
  cat > "${SCRATCH_DIR}/phase3_jax.sbatch" << EOF
#!/bin/bash
#SBATCH --job-name=lhs_jax
#SBATCH --output=${SCRATCH_DIR}/phase3_%A_%a.out
#SBATCH --error=${SCRATCH_DIR}/phase3_%A_%a.err
#SBATCH --partition=${GPU_PARTITION}
#SBATCH --array=${ARRAY_RANGE}%10
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=${P3_CPUS}
#SBATCH --gpus-per-node=1
#SBATCH --mem=${P3_MEM}
#SBATCH --time=${P3_TIME}

set -euo pipefail
module purge
module load rasterio/1.4.3-foss-2024a \
            scikit-learn/1.6.1-gfbf-2024a \
            jax/0.6.2-gfbf-2024a-CUDA-12.6.0 \
            numba/0.60.0-foss-2024a  \
            scikit-image/0.25.0-foss-2024a

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}:\${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="\${TMPDIR:-/tmp}/numba_cache_\${SLURM_JOB_ID:-\$\$}_\${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "\$NUMBA_CACHE_DIR"

export OMP_NUM_THREADS=${P3_CPUS}

echo "Phase 3 JAX | Config \${SLURM_ARRAY_TASK_ID} | Node: \${SLURM_NODELIST}"
echo "JAX backend: \$(python -c 'import jax; print(jax.default_backend())' 2>/dev/null || echo UNKNOWN)"
cd "${PROJECT_DIR}"

IE_FLAG=""
[ "${INCLUDE_IE}" = "1" ] && IE_FLAG="--include-ie"

python benchmark/scripts/run_lhs_equivalence.py \\
  --config-id   \${SLURM_ARRAY_TASK_ID} \\
  --n-configs   ${N_CONFIGS} \\
  --height      ${HEIGHT} \\
  --width       ${WIDTH} \\
  --workers     ${P3_CPUS} \\
  --seed        ${SEED} \\
  --design      ${DESIGN} ${STEPS_FLAG} \\
  --data-dir    "${DATA_DIR}" \\
  --grid        "${GRID}" \\
  --output      "${OUTPUT_DIR}" \\
  --skip-r \\
  --skip-numba \${IE_FLAG}

echo "Config \${SLURM_ARRAY_TASK_ID} JAX done: \$(date)"
EOF

  echo "Submitting Phase 3 (JAX GPU, ${N_CONFIGS} tasks, parallel with Phases 1-2)..."
  JOB3=$(sbatch --parsable "${SCRATCH_DIR}/phase3_jax.sbatch")
  echo "  Job ID: ${JOB3}"
  SUBMITTED+=("$JOB3")
else
  echo "Skipping Phase 3 (JAX GPU) — not in PHASES"
fi

# ── Phase 4: Summary ──────────────────────────────────────────────────────────
cat > "${SCRATCH_DIR}/phase4_summary.sbatch" << EOF
#!/bin/bash
#SBATCH --job-name=lhs_summary
#SBATCH --output=${SCRATCH_DIR}/phase4_%j.out
#SBATCH --error=${SCRATCH_DIR}/phase4_%j.err
#SBATCH --partition=${CPU_PARTITION}
#SBATCH --cpus-per-task=${P4_CPUS}
#SBATCH --mem=${P4_MEM}
#SBATCH --time=${P4_TIME}

set -euo pipefail
module purge
module load numba/0.62.0-foss-2025a rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a scikit-image/0.25.0-foss-2025a

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}:\${PYTHONPATH:-}"

# Numba caches compiled kernels on disk and invalidates that cache on the
# defining module only (parlamap.py), not on functions it calls from other
# modules such as utils.py. A shared cache can therefore serve a kernel
# compiled from superseded source. Giving each job its own cache directory
# removes the possibility, and avoids array tasks racing on one cache.
export NUMBA_CACHE_DIR="\${TMPDIR:-/tmp}/numba_cache_\${SLURM_JOB_ID:-\$\$}_\${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "\$NUMBA_CACHE_DIR"

cd "${PROJECT_DIR}"

echo "Phase 4: Summarising LHS results | Node: \${SLURM_NODELIST}"
python benchmark/scripts/run_lhs_equivalence.py \\
  --summarize-only \\
  --n-configs ${N_CONFIGS} \\
  --seed      ${SEED} \\
  --design    ${DESIGN} ${STEPS_FLAG} \\
  --output    "${OUTPUT_DIR}"

echo "Summary done: \$(date)"
echo "Results: ${OUTPUT_DIR}/lhs_equivalence_summary.csv"
EOF

JOB4="not submitted"
if want summary; then
  DEP_ARGS=()
  if [ ${#SUBMITTED[@]} -gt 0 ]; then
    DEP_ARGS=(--dependency="afterany:$(IFS=:; echo "${SUBMITTED[*]}")")
  fi
  echo "Submitting Phase 4 (summary, after the phases submitted above)..."
  JOB4=$(sbatch --parsable ${DEP_ARGS[@]+"${DEP_ARGS[@]}"} "${SCRATCH_DIR}/phase4_summary.sbatch")
  echo "  Job ID: ${JOB4}"
fi

echo ""
echo "========================================================"
echo "Pipeline submitted:"
echo "  Phase 1 (R,       ${N_CONFIGS} tasks):  ${JOB1}"
echo "  Phase 2 (Numba,   ${N_CONFIGS} tasks):  ${JOB2}"
echo "  Phase 3 (JAX GPU, ${N_CONFIGS} tasks):  ${JOB3}"
echo "  Phase 4 (summary):                 ${JOB4}"
echo ""
echo "Monitor:  squeue -u \$USER"
echo "Logs:     ${SCRATCH_DIR}/"
echo "Results:  ${OUTPUT_DIR}/lhs_equivalence_summary.csv"
echo "========================================================"
exit 0
