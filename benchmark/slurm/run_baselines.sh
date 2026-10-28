#!/bin/bash
#SBATCH --job-name=lamap_baselines
#SBATCH --output=benchmark_logs/baselines/baselines_%A_%a.out
#SBATCH --error=benchmark_logs/baselines/baselines_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=1-8

#------------------------------------------------------------------------------
# Reference models on the LAMAP cross-validation folds: MaxEnt (elapid) and
# logistic regression on every distinct fold and buffer, and LAMAP (Numba)
# recomputed at k = 20 and all sites on the 4 km spatial folds and all random
# folds, so that Kvamme's gain is measured on its surfaces. Every surface is
# scored by AUC against the whole landscape, by AUC against the test fold's
# own region (spatial folds), and by Kvamme's gain at the top 10 and 20 %.
#
# ARRAY LAYOUT (mode, dataset, modality); each task runs both fold types
#   1-4 fitted  MaxEnt and LR, in a self-contained venv (elapid, see below)
#   5-8 lamap   LAMAP at k = 20 and all, on the Numba stack of run_cv.sh, so
#               the surfaces are those the CV scored
#   1,5 cyprus hellenistic          dem
#   2,6 cyprus hellenistic          landsat_rns
#   3,7 sagalassos roman_imperial   dem
#   4,8 sagalassos roman_imperial   landsat_rns
# The two modes write to separate directories under RESULTS_DIR (fitted/,
# lamap/), so no two tasks append to the same file.
#
# WORK PER TASK (distinct folds only)
#   MaxEnt, LR: (distinct spatial folds x 5 buffers + 50 random folds) fits,
#               Cyprus 200, Sagalassos 135, each ~5 s to fit and ~17 s to
#               score a full surface (MaxEnt; LR ~1 s)
#   LAMAP:      (distinct spatial folds + 50 random folds) x 2 k, Cyprus 160,
#               Sagalassos 134 surfaces, ~9 s at k = 20 and ~36 s at all sites
#   about 2-3 h per task. Rows are appended as they finish and skipped on
#   resubmit, so a resubmit resumes.
#
# INPUTS COME FROM THE run_cv.sh RESULTS
#   CV_DIR must hold run_cv.py's output for this dataset and modality: the
#   fold files folds_<protocol>_<partition>.csv, the input stack under
#   spatial/<name>/inputs/, and cv_results.csv, against which the recomputed
#   LAMAP AUC is checked in the log. The partitions are read from these fold
#   files, so the folds are exactly those of the LAMAP runs.
#
# ONE-TIME SETUP: elapid 1.0.4 requires numpy>=2 and scikit-learn>=1.8, which
# the foss-2024a modules cannot provide (their pandas is built against numpy 1),
# so the fitted tasks run in a self-contained venv of PyPI wheels on the bare
# Python module, with no cluster Python packages on the path:
#   module purge
#   module load $PYTHON_MODULE
#   python -m venv .venvs/pylamap_baselines
#   PYTHONNOUSERSITE=1 .venvs/pylamap_baselines/bin/pip install \
#       elapid==1.0.4 numpy pandas rasterio scikit-learn scikit-image
# PYTHONNOUSERSITE keeps packages in ~/.local out of the install, as the job
# runs with it set and would not see them.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/baselines
#
# Usage:
#   sbatch benchmark/slurm/run_baselines.sh
#   sbatch --array=1,2,5,6 benchmark/slurm/run_baselines.sh        # Cyprus only
#   sbatch --array=5-8 benchmark/slurm/run_baselines.sh            # LAMAP only
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
CV_DIR="${CV_DIR:-${PROJECT_DIR}/results/cv_v2}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/cv_baselines}"
VENV="${VENV:-${PROJECT_DIR}/.venvs/pylamap_baselines}"
PYTHON_MODULE="${PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"
WORKERS=16

TASKS=(
  "cyprus hellenistic dem"
  "cyprus hellenistic landsat_rns"
  "sagalassos roman_imperial dem"
  "sagalassos roman_imperial landsat_rns"
)
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
if [ "$TASK" -le 4 ]; then MODE=fitted; else MODE=lamap; fi
read -r DATASET PERIOD MODALITY <<< "${TASKS[$(((TASK - 1) % 4))]}"
NAME="${DATASET}_${PERIOD}_${MODALITY}"

echo "========================================"
echo "Baselines ($MODE) — $DATASET $PERIOD $MODALITY"
echo "========================================"
echo "Job ID:  $SLURM_JOB_ID  (array task $TASK)"
echo "Node:    $SLURM_NODELIST"
echo "CV dir:  $CV_DIR"
echo "Started: $(date)"
echo ""

for f in "$CV_DIR/spatial/$NAME/inputs/$NAME.tif" "$CV_DIR/spatial/$NAME/cv_results.csv" \
         "$CV_DIR/uniform/$NAME/cv_results.csv"; do
    [ -f "$f" ] || { echo "ERROR: missing $f (run run_cv.sh first)"; exit 1; }
done
ls "$CV_DIR"/spatial/"$NAME"/folds_spatial_*.csv >/dev/null 2>&1 \
    || { echo "ERROR: no spatial fold files in $CV_DIR/spatial/$NAME"; exit 1; }

cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:  %H' 2>/dev/null
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${TASK}"
mkdir -p "$NUMBA_CACHE_DIR"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$WORKERS

module purge
if [ "$MODE" = fitted ]; then
    module load "$PYTHON_MODULE" \
        || { echo "ERROR: could not load '$PYTHON_MODULE'."; exit 1; }
    [ -x "$VENV/bin/python" ] || { echo "ERROR: no venv at $VENV (see ONE-TIME SETUP)"; exit 1; }
    "$VENV/bin/python" -c "import elapid" \
        || { echo "ERROR: elapid not importable from $VENV"; exit 1; }
    PYTHON="$VENV/bin/python"
    MODELS="maxent lr"
else
    module load numba/0.62.0-foss-2025a \
                Pillow/11.3.0-GCCcore-14.2.0 \
                scikit-image/0.25.0-foss-2025a \
                rasterio/1.5.0-foss-2025a \
                scikit-learn/1.7.0-gfbf-2025a \
        || { echo "ERROR: could not load the foss-2025a modules."; exit 1; }
    PYTHON=python
    MODELS="lamap"
fi

"$PYTHON" benchmark/scripts/run_baselines.py \
    --dataset    "$DATASET"  \
    --period     "$PERIOD"   \
    --modality   "$MODALITY" \
    --data-dir   "$DATA_ROOT" \
    --cv-dir     "$CV_DIR"   \
    --models     $MODELS     \
    --lamap-k    20 0        \
    --lamap-buffers-km 4     \
    --workers    "$WORKERS"  \
    --output     "$RESULTS_DIR/$MODE"
EXIT_CODE=$?

echo ""
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
