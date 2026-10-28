#!/bin/bash
#SBATCH --job-name=lamap_cv
#SBATCH --output=benchmark_logs/cv/cv_%A_%a.out
#SBATCH --error=benchmark_logs/cv/cv_%A_%a.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --array=1-8

#------------------------------------------------------------------------------
# Presence-only k-fold CV of LAMAP: uniform vs spatial folds, Numba backend.
#
# ARRAY LAYOUT (dataset, modality, protocol)
#   1 cyprus hellenistic      dem      uniform
#   2 cyprus hellenistic      dem      spatial
#   3 cyprus hellenistic      landsat_rns  uniform
#   4 cyprus hellenistic      landsat_rns  spatial
#   5 sagalassos roman_imperial dem      uniform
#   6 sagalassos roman_imperial dem      spatial
#   7 sagalassos roman_imperial landsat_rns  uniform
#   8 sagalassos roman_imperial landsat_rns  spatial
#
# landsat_rns = red, NIR and SWIR1 of the surface-reflectance composite. On the
# 2026-10-06 band comparison (seed 0, k = 15, 4 km buffer) it matched or beat
# all seven bands on every fold type (Cyprus +0.06/+0.07, Sagalassos +0.00),
# and the first three principal components did worse.
#
# GRID PER TASK
#   seeds 0-9 (duplicate spatial partitions are skipped by run_cv.py),
#   5 folds, k in {5, 10, 15, 20, all}, weighting in {none, exponential 1.0},
#   buffers {0, 1, 2, 4, 8} km for spatial.
#   uniform: 10 x 5 x 5 x 2      =   500 surfaces
#   spatial: <=10 x 5 x 5 x 5 x 2 = <=2,500 surfaces
#   ~9 s per surface at k = 15 on 16 cores (k-sweep), ~45 s at k = all, so a
#   spatial task is roughly 10-15 h. run_cv.py appends each row as it
#   finishes and skips existing rows, so a resubmit resumes.
#
# DATA_ROOT must hold the regenerated (post 2026-09-03) store layout:
#   cyprus/labels/hellenistic_labels_radius={295_with_ids,1}.tif
#   cyprus/multiband/nasadem_bottom_left/{bronze_age_lamap5,landsat_sr_median_jjas_2020_2024}.tif
#   sagalassos/labels/roman_imperial_labels_radius={295,1}_with_ids.tif
#   sagalassos/multiband/roman_imperial_lamap8.tif
#   sagalassos/features/landsat_sr_median_jjas_2020_2024.tif
#   (Landsat composites: preprocessing/landsat_composite.py; copy them to the
#   cluster store alongside the terrain stacks)
# Each task checks for its own label and feature rasters before starting.
#
# SLURM cannot expand variables in #SBATCH directives, so create the log
# directory before the first submit:
#   mkdir -p benchmark_logs/cv
#
# Usage:
#   sbatch benchmark/slurm/run_cv.sh
#   sbatch --array=1-4 benchmark/slurm/run_cv.sh                # Cyprus only
#   sbatch --export=ALL,SEEDS="0 1 2" benchmark/slurm/run_cv.sh
#
# Regional rerun (spatial folds scored a second time against their own
# region's negatives, auc_regional; unweighted only, 3,000 surfaces):
#   sbatch --array=2,4,6,8 \
#     --export=ALL,WEIGHTFUNS=none,RESULTS_DIR=results/cv_regional \
#     benchmark/slurm/run_cv.sh
#------------------------------------------------------------------------------

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results/cv}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
WEIGHTFUNS="${WEIGHTFUNS:-none exponential:1.0}"
WORKERS=16

TASKS=(
  "cyprus hellenistic dem uniform"
  "cyprus hellenistic dem spatial"
  "cyprus hellenistic landsat_rns uniform"
  "cyprus hellenistic landsat_rns spatial"
  "sagalassos roman_imperial dem uniform"
  "sagalassos roman_imperial dem spatial"
  "sagalassos roman_imperial landsat_rns uniform"
  "sagalassos roman_imperial landsat_rns spatial"
)
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}
read -r DATASET PERIOD MODALITY PROTOCOL <<< "${TASKS[$((TASK - 1))]}"

echo "========================================"
echo "LAMAP CV — $DATASET $PERIOD $MODALITY $PROTOCOL"
echo "========================================"
echo "Job ID:  $SLURM_JOB_ID  (array task $TASK)"
echo "Node:    $SLURM_NODELIST"
echo "Seeds:   $SEEDS"
echo "Weights: $WEIGHTFUNS"
echo "Started: $(date)"
echo ""

case "$DATASET:$MODALITY" in
  cyprus:dem)              FEATURES="cyprus/multiband/nasadem_bottom_left/bronze_age_lamap5.tif" ;;
  cyprus:landsat*)         FEATURES="cyprus/multiband/nasadem_bottom_left/landsat_sr_median_jjas_2020_2024.tif" ;;
  sagalassos:dem)          FEATURES="sagalassos/multiband/${PERIOD}_lamap8.tif" ;;
  sagalassos:landsat*)     FEATURES="sagalassos/features/landsat_sr_median_jjas_2020_2024.tif" ;;
esac
case "$DATASET" in
  cyprus)     LABELS="cyprus/labels/${PERIOD}_labels_radius=295_with_ids.tif" ;;
  sagalassos) LABELS="sagalassos/labels/${PERIOD}_labels_radius=295_with_ids.tif" ;;
esac
for f in "$LABELS" "$FEATURES"; do
    [ -f "$DATA_ROOT/$f" ] || { echo "ERROR: missing $DATA_ROOT/$f"; exit 1; }
done

cd "$PROJECT_DIR" || exit 1
git log -1 --format='Commit:  %H' 2>/dev/null
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR:${PYTHONPATH:-}"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-$$}_${TASK}"
mkdir -p "$NUMBA_CACHE_DIR"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$WORKERS

module purge
module load numba/0.62.0-foss-2025a \
            Pillow/11.3.0-GCCcore-14.2.0 \
            scikit-image/0.25.0-foss-2025a \
            rasterio/1.5.0-foss-2025a \
            scikit-learn/1.7.0-gfbf-2025a \
    || { echo "ERROR: could not load the foss-2025a modules."; exit 1; }

BUFFERS="0"
[ "$PROTOCOL" = "spatial" ] && BUFFERS="0 1 2 4 8"

python benchmark/scripts/run_cv.py \
    --dataset    "$DATASET"  \
    --period     "$PERIOD"   \
    --modality   "$MODALITY" \
    --data-dir   "$DATA_ROOT" \
    --protocols  "$PROTOCOL" \
    --seeds      $SEEDS      \
    --buffers-km $BUFFERS    \
    --k-values   5 10 15 20 0 \
    --weightfun  $WEIGHTFUNS \
    --workers    "$WORKERS"  \
    --output     "$RESULTS_DIR/$PROTOCOL"
EXIT_CODE=$?

echo ""
echo "Finished: $(date)  exit $EXIT_CODE"
exit $EXIT_CODE
