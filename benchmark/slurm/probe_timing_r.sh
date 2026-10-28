#!/bin/bash
#SBATCH --job-name=lamap_probe_r
#SBATCH --output=benchmark_logs/timing/probe_r_%j.out
#SBATCH --error=benchmark_logs/timing/probe_r_%j.err
#SBATCH --partition=zen5_mpi
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=04:00:00

#------------------------------------------------------------------------------
# Walltime probe for run_timing_r.sh — R, full Cyprus, all 108 sites, k=15.
#
# Measures R's per-land-cell cost on a band of rows at several SNOW worker
# counts and projects the full-grid wall-clock for each, so --time and
# --cpus-per-task in run_timing_r.sh can be set from a measurement.
#
# WHAT IS MEASURED
#   Cost is per LAND cell: parLamapCaller returns NA for nodata cells before
#   lamap() runs, so sea rows are close to free and a band's cost follows its
#   land-cell count, not its pixel count. The land mask here applies the same
#   test as that dispatch guard (non-finite, -32768 or -9999 in any band after
#   rounding).
#
#   Per-cell cost is close to uniform over land at k=15: every evaluated cell
#   orders all 108 sites and evaluates the same 32,767-term unionIndependent,
#   so one contiguous band is representative of the grid.
#
#   run_benchmark.R's timer also covers setup that does not scale with cells
#   (knownsitePcdfs, prepCombinations, SNOW start-up and clusterExport). Each
#   worker count therefore runs two nested bands, SHORT and LONG (2x the land
#   cells), centred on the land-weighted median row:
#       rate     = (t_long - t_short) / (land_long - land_short)   [s / cell]
#       overhead =  t_short - rate * land_short                    [s]
#       full     =  overhead + rate * land_total                   [s]
#
# COST
#   The two bands together cover 3 * LAND_FRAC of the land cells per worker
#   count. At the default 0.25% and the 78.7 h 16-worker baseline, that is
#   <= 0.6 h per worker count and <= 1.8 h for all three, less wherever SNOW
#   scales. All runs share one node, so the worker counts are compared on the
#   same hardware.
#
# Outputs go to a per-job scratch directory, never RESULTS_DIR: the probe's
# partial surfaces must not enter the timing tables, and run_benchmark.R skips
# any config whose result JSON already exists.
#
# Usage:
#   sbatch benchmark/slurm/probe_timing_r.sh
#   sbatch --export=ALL,WORKER_LIST="64 32",LAND_FRAC=0.005 benchmark/slurm/probe_timing_r.sh
#------------------------------------------------------------------------------

# Configuration — must match run_timing_r.sh.
DATA_TYPE="cyprus"
GRID="${GRID:-bottom_left}"
HEIGHT=2424
WIDTH=2025
MAXSITES=15
N_SITES=0
WEIGHTFUN="none"

WORKER_LIST="${WORKER_LIST:-64 32 16}"
LAND_FRAC="${LAND_FRAC:-0.0025}"   # SHORT band's share of land cells; LONG is 2x
SAFETY="${SAFETY:-1.3}"            # suggested --time = SAFETY * projected wall

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/cyprus/}"
SCRATCH_DIR="${SCRATCH_DIR:-${PROJECT_DIR}/benchmark_logs/timing}"
PROBE_DIR="$SCRATCH_DIR/probe_r_${SLURM_JOB_ID:-$$}"

# Feature raster per grid, as in grid_table in run_benchmark.R.
case $GRID in
    bottom_left)       RASTER="multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif" ;;
    full)              RASTER="multiband/nasadem/bronze_age_multiband_5band.tif" ;;
    bottom_left_7band) RASTER="multiband/nasadem_bottom_left/bronze_age_multiband.tif" ;;
    full_7band)        RASTER="multiband/nasadem/bronze_age_multiband.tif" ;;
    *) echo "Unknown GRID: $GRID"; exit 1 ;;
esac
RASTER="${DATA_DIR%/}/$RASTER"

echo "========================================"
echo "LAMAP walltime probe — R (all 108 sites)"
echo "========================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURM_NODELIST"
echo "CPUs:     $SLURM_CPUS_PER_TASK"
echo "Workers:  $WORKER_LIST"
echo "Config:   $DATA_TYPE $GRID ${HEIGHT}x${WIDTH}, k=$MAXSITES, sites=ALL"
echo "Bands:    SHORT = ${LAND_FRAC} of land cells, LONG = 2x"
echo "Started:  $(date)"
echo "========================================"
echo ""

mkdir -p "$PROBE_DIR"
cd "$PROJECT_DIR" || exit 1

module purge
module load R/4.5.1-gfbf-2025a R-bundle-CRAN/2025.10-foss-2025a \
    || { echo "ERROR: could not load the R modules."; exit 1; }
lscpu | grep -m1 'Model name' | sed 's/.*: *//'
echo ""

# Land cells per row, and two nested bands centred on the land-weighted median
# row. Prints: TOTAL S_START S_END S_LAND L_START L_END L_LAND
BANDS_R="$PROBE_DIR/bands.R"
cat > "$BANDS_R" <<'EOF'
suppressMessages(library(raster))
a <- commandArgs(trailingOnly = TRUE)
s <- stack(a[1])
if (nrow(s) != as.integer(a[2]) || ncol(s) != as.integer(a[3])) {
  stop(sprintf("raster is %dx%d, timing config is %sx%s", nrow(s), ncol(s), a[2], a[3]))
}
v    <- round(getValues(s))
land <- rowSums(!is.finite(v) | v == -32768 | v == -9999) == 0
per_row <- rowSums(matrix(land, nrow = nrow(s), byrow = TRUE))
total   <- sum(per_row)
centre  <- which(cumsum(per_row) >= total / 2)[1]
band <- function(target) {
  lo <- centre; hi <- centre
  while (sum(per_row[lo:hi]) < target) {
    lo <- max(1, lo - 1); hi <- min(nrow(s), hi + 1)
  }
  c(lo, hi, sum(per_row[lo:hi]))
}
frac  <- as.numeric(a[4])
short <- band(frac * total)
# LONG must hold more land than SHORT, or the rate has a zero denominator.
long  <- band(max(2 * frac * total, short[3] + 1))
cat(total, short, long, "\n")
EOF

read -r TOTAL_LAND S_START S_END S_LAND L_START L_END L_LAND \
    < <(Rscript "$BANDS_R" "$RASTER" "$HEIGHT" "$WIDTH" "$LAND_FRAC")
if [ -z "$L_LAND" ]; then
    echo "ERROR: land-band computation failed for $RASTER"; exit 1
fi
echo "Land cells: $TOTAL_LAND of $((HEIGHT * WIDTH))"
echo "SHORT band: rows $S_START-$S_END, $S_LAND land cells"
echo "LONG  band: rows $L_START-$L_END, $L_LAND land cells"
echo ""

SUMMARY="$PROBE_DIR/summary.tsv"
printf "workers\tband\tland\truntime_s\n" > "$SUMMARY"

for W in $WORKER_LIST; do
    for BAND in short long; do
        if [ "$BAND" = short ]; then R0=$S_START; R1=$S_END; LAND=$S_LAND
        else                         R0=$L_START; R1=$L_END; LAND=$L_LAND; fi
        NAME="probe_w${W}_${BAND}"
        echo "---- $NAME: rows $R0-$R1 ($LAND land cells), $(date) ----"
        Rscript benchmark/R/run_benchmark.R \
            --data-type   "$DATA_TYPE"  \
            --grid        "$GRID"       \
            --data-dir    "$DATA_DIR"   \
            --height      "$HEIGHT"     \
            --width       "$WIDTH"      \
            --maxsites    "$MAXSITES"   \
            --n-sites     "$N_SITES"    \
            --workers     "$W"          \
            --weightfun   "$WEIGHTFUN"  \
            --rows        "$R0" "$R1"   \
            --output-name "$NAME"       \
            --output      "$PROBE_DIR"
        JSON="$PROBE_DIR/${NAME}_r_result.json"
        if [ ! -f "$JSON" ]; then
            echo "ERROR: $NAME wrote no result JSON; skipping"; continue
        fi
        T=$(sed -n 's/.*"runtime_seconds": *\([0-9.eE+-]*\).*/\1/p' "$JSON")
        printf "%s\t%s\t%s\t%s\n" "$W" "$BAND" "$LAND" "$T" >> "$SUMMARY"
        # The probe keeps timings only; the surfaces are full-grid TIFs.
        rm -f "$PROBE_DIR/${NAME}_r.tif"
    done
done

echo ""
echo "========================================"
echo "Projection to the full grid ($TOTAL_LAND land cells)"
echo "========================================"
awk -F'\t' -v total="$TOTAL_LAND" -v safety="$SAFETY" '
    NR == 1 { next }
    { land[$1, $2] = $3; t[$1, $2] = $4; if (!($1 in seen)) { seen[$1] = 1; order[++n] = $1 } }
    END {
        for (i = 1; i <= n; i++) {
            w = order[i]
            if (!((w, "short") in t) || !((w, "long") in t)) continue
            rate[w] = (t[w, "long"] - t[w, "short"]) / (land[w, "long"] - land[w, "short"])
            over[w] = t[w, "short"] - rate[w] * land[w, "short"]
            full[w] = (over[w] + rate[w] * total) / 3600
        }
        printf "%8s %12s %12s %12s %14s %10s\n",
               "workers", "ms/cell", "overhead_s", "full_h", "suggest_time", "vs_16w"
        for (i = 1; i <= n; i++) {
            w = order[i]
            if (!(w in full)) { printf "%8s  incomplete\n", w; continue }
            hrs = int(safety * full[w]) + 1
            printf "%8s %12.3f %12.0f %12.1f %11d:00:00", w, 1000 * rate[w], over[w], full[w], hrs
            printf " %9s\n", (16 in full) ? sprintf("%.2fx", full[16] / full[w]) : "-"
        }
        print ""
        print "full_h       projected wall-clock of one run_timing_r.sh task"
        print "suggest_time " safety "x full_h, rounded up to the hour"
        print "vs_16w       speedup over 16 workers (needs 16 in WORKER_LIST)"
        print "A negative overhead_s means run-to-run noise exceeds the setup cost;"
        print "raise LAND_FRAC if the rate looks unstable."
    }' "$SUMMARY"
echo ""
echo "Raw timings: $SUMMARY"

# Peak memory of the batch step, including the SNOW worker processes where the
# accounting plugin tracks the process tree.
sstat -j "${SLURM_JOB_ID}.batch" --format=MaxRSS,MaxRSSNode 2>/dev/null || true

echo "Finished: $(date)"
