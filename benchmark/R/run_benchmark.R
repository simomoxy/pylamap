#!/usr/bin/env Rscript
#
# R LAMAP Benchmark Script
#
# Self-contained R benchmark for LAMAP performance evaluation.
# Sources all required LAMAP functions from the R/ directory.
#
# Usage:
#   Rscript R/run_benchmark.R [OPTIONS]
#
# Options:
#   --height N            Raster height in pixels (default: 100)
#   --width N             Raster width in pixels (default: 100)
#   --maxsites N          Maximum number of sites (default: 10)
#   --workers N           Number of SNOW workers (default: 4)
#   --data-type TYPE      Data type: "mock" or "cyprus" (default: mock)
#   --grid NAME           Cyprus grid: bottom_left, full, bottom_left_7band,
#                         full_7band (default: bottom_left). Must match the
#                         --grid passed to the Python harnesses.
#   --output DIR          Output directory (default: results/benchmark)
#   --rows START END      Process rows START to END (default: all)
#   --interpolate         Use Hyman spline interpolation (default: FALSE)
#   --weightfun TYPE      Weight function: "none", "uniform", "exponential" (default: none)
#   --weight-param N      Weight parameter lambda (default: 1.0)
#   --steps-scalar N      Multiply computed std steps by this scalar (default: 1.0)
#   --normalization TYPE  Feature normalization: "none" or "minmax" (default: none)
#   --pca N               Number of PCA components, 0 = disabled (default: 0)
#   --raster-path PATH    Use this pre-processed raster TIF (bypasses data loading)
#   --sites-csv PATH      Use this pre-processed sites CSV (bypasses data loading)
#   --steps-vec S1,S2,... Explicit comma-separated step sizes (bypasses std computation)
#   --force               Rerun even if this configuration's result JSON exists
#
# Constraint: --normalization minmax requires --interpolate (minmax floats break
#             integer exact-match ECDF lookup when interpolate=FALSE).
#
# Examples:
#   Rscript R/run_benchmark.R --height 100 --width 100 --maxsites 10 --workers 4
#   Rscript R/run_benchmark.R --data-type cyprus --height 500 --width 500 --maxsites 15
#   Rscript R/run_benchmark.R --interpolate --normalization minmax --pca 5 --maxsites 15
# ------------------------------------------------------------------------------

library(raster)
library(snow)

# Parse command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Default values
height <- 100
width <- 100
maxsites <- 10     # neighbourhood size k: nearest sites selected PER CELL
n_sites_load <- 0  # how many sites to LOAD (0 = all available). Data-size knob.
all_sites <- FALSE
# Drop known-site samples that sit on nodata, and blank nodata cells in the
# output. Default TRUE, matching both Python harnesses; --no-mask-nodata is
# only for reproducing pre-masking numbers.
mask_nodata <- TRUE # TRUE = treat a crop as a tile of the full island (see below)
data_dir_override <- NULL
# Which Cyprus grid to read. Must stay in step with _CYPRUS_GRIDS in
# run_benchmark_jax.py and run_benchmark_numba.py so all three backends
# benchmark the same cells.
grid <- "bottom_left"
workers <- 4
data_type <- "mock"
output_dir <- "../results"
rows <- NULL        # NULL = process all rows
raster_path_override <- NULL
sites_csv_path <- NULL
steps_vec_override <- NULL
config_name_override <- NULL
interpolate <- FALSE
weightfun_str <- "none"
weight_param <- 1.0
steps_scalar <- 1.0
normalization <- "none"
pca_components <- 0L
force <- FALSE      # FALSE = an existing result JSON means done (resumable sweeps)

# Parse arguments
i <- 1
while (i <= length(args)) {
  if (args[i] == "--height" && i + 1 <= length(args)) {
    height <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--width" && i + 1 <= length(args)) {
    width <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--maxsites" && i + 1 <= length(args)) {
    maxsites <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--n-sites" && i + 1 <= length(args)) {
    n_sites_load <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--all-sites") {
    all_sites <- TRUE
    i <- i + 1
  } else if (args[i] == "--no-mask-nodata") {
    mask_nodata <- FALSE
    i <- i + 1
  } else if (args[i] == "--force") {
    force <- TRUE
    i <- i + 1
  } else if (args[i] == "--data-dir" && i + 1 <= length(args)) {
    data_dir_override <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--grid" && i + 1 <= length(args)) {
    grid <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--workers" && i + 1 <= length(args)) {
    workers <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--data-type" && i + 1 <= length(args)) {
    data_type <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--output" && i + 1 <= length(args)) {
    output_dir <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--rows" && i + 2 <= length(args)) {
    rows <- c(as.integer(args[i + 1]), as.integer(args[i + 2]))
    i <- i + 3
  } else if (args[i] == "--interpolate") {
    interpolate <- TRUE
    i <- i + 1
  } else if (args[i] == "--weightfun" && i + 1 <= length(args)) {
    weightfun_str <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--weight-param" && i + 1 <= length(args)) {
    weight_param <- as.numeric(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--steps-scalar" && i + 1 <= length(args)) {
    steps_scalar <- as.numeric(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--normalization" && i + 1 <= length(args)) {
    normalization <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--pca" && i + 1 <= length(args)) {
    pca_components <- as.integer(args[i + 1])
    i <- i + 2
  } else if (args[i] == "--raster-path" && i + 1 <= length(args)) {
    raster_path_override <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--sites-csv" && i + 1 <= length(args)) {
    sites_csv_path <- args[i + 1]
    i <- i + 2
  } else if (args[i] == "--steps-vec" && i + 1 <= length(args)) {
    steps_vec_override <- as.numeric(strsplit(args[i + 1], ",")[[1]])
    i <- i + 2
  } else if (args[i] == "--output-name" && i + 1 <= length(args)) {
    config_name_override <- args[i + 1]
    i <- i + 2
  } else {
    cat(sprintf("Unknown argument: %s\n", args[i]))
    i <- i + 1
  }
}

# Validate constraint: minmax normalization requires interpolation
if (normalization == "minmax" && !interpolate) {
  stop("--normalization minmax requires --interpolate: minmax produces floats which break R's integer exact-match ECDF lookup")
}
if (!weightfun_str %in% c("none", "uniform", "exponential")) {
  stop(sprintf("Unknown --weightfun '%s'. Use: none, uniform, exponential", weightfun_str))
}

# Configuration
interp_str <- if (interpolate) "interp" else "floor"
# How many mock sites a raster of this size can hold: site coordinates are
# sampled without replacement below, so this is a hard ceiling. Mirrors
# mock_site_capacity() in run_benchmark_numba.py.
mock_site_capacity <- function(h, w) {
  m <- max(5, min(h, w) %/% 10)
  min(h - 2 * m, w - 2 * m) + 1
}

# Clamp before naming so the filename records what is actually generated.
# --raster-path/--sites-csv bypass generation entirely, so the mock clamp must
# not run: it used to report mock_site_capacity() (81 on a 100x100 raster) as
# the site count of a prepared CSV that actually held 20.
external <- !is.null(raster_path_override) && !is.null(sites_csv_path)
if (external) {
  n_sites_load <- length(unique(read.csv(sites_csv_path)$id))
  data_type_tag <- "extern"
} else {
  data_type_tag <- data_type
  if (data_type == "mock") {
    n_mock <- if (n_sites_load > 0) n_sites_load else 108
    n_sites_load <- min(n_mock, mock_site_capacity(height, width))
  }
}

# Records the site count and k separately, matching the Python harnesses, so a
# result file is unambiguous about which of the two was varied.
sites_tag <- if (n_sites_load > 0) as.character(n_sites_load) else "all"
config_name_auto <- sprintf("%dx%d_sites%s_k%d_workers%d_%s_%s_wf%s_sc%.2f_nm%s_pca%d",
                       height, width, sites_tag, maxsites, workers, data_type_tag,
                       interp_str, weightfun_str, steps_scalar, normalization, pca_components)
config_name <- if (!is.null(config_name_override)) config_name_override else config_name_auto

cat("========================================\n")
cat("R LAMAP Benchmark\n")
cat("========================================\n")
cat(sprintf("Configuration: %s\n", config_name))
cat(sprintf("  Raster size:   %dx%d\n", height, width))
cat(sprintf("  Sites loaded:  %s\n", sites_tag))
cat(sprintf("  k (per cell):  %d\n", maxsites))
cat(sprintf("  SNOW workers:  %d\n", workers))
cat(sprintf("  Data type:     %s\n", data_type_tag))
cat(sprintf("  Interpolate:   %s\n", interpolate))
cat(sprintf("  Weightfun:     %s\n", weightfun_str))
cat(sprintf("  Weight param:  %.4f\n", weight_param))
cat(sprintf("  Steps scalar:  %.4f\n", steps_scalar))
cat(sprintf("  Normalization: %s\n", normalization))
cat(sprintf("  PCA:           %d\n", pca_components))
if (!is.null(rows)) {
  cat(sprintf("  Rows:          %d-%d\n", rows[1], rows[2]))
}
cat("========================================\n")
cat("\n")

# Get project directory - use working directory
# Resolve the repo root from THIS script's location, not from the caller's
# working directory. getwd() only worked when Rscript happened to be invoked
# from the project root; run from anywhere else the source() calls below failed
# with "cannot open the connection", and the pipeline that swallowed the exit
# code reported it as a clean run that simply wrote no output.
script_path <- sub("^--file=", "",
                   grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])
project_dir <- if (!is.na(script_path)) {
  normalizePath(file.path(dirname(script_path), "..", ".."))
} else {
  getwd()   # sourced interactively rather than via Rscript
}

# Source LAMAP functions
cat("Loading LAMAP functions...\n")
source(file.path(project_dir, "benchmark", "R", "jecdf.R"))
source(file.path(project_dir, "benchmark", "R", "lamap.R"))
source(file.path(project_dir, "benchmark", "R", "parlamap.R"))
source(file.path(project_dir, "benchmark", "R", "utils.R"))
source(file.path(project_dir, "benchmark", "R", "weight.R"))
source(file.path(project_dir, "benchmark", "R", "unionIndependent.R"))
cat("  All functions loaded\n")
cat("\n")

# Create output directory
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Output paths
output_path <- file.path(output_dir, paste0(config_name, "_r.tif"))
json_path <- file.path(output_dir, paste0(config_name, "_r_result.json"))

# Check for existing results
if (file.exists(json_path) && !force) {
  cat(sprintf("RESULT: Task (%s) - SKIPPED (already exists)\n", config_name))
  quit(status = 0)
}

# Prepare data: either from pre-processed files (LHS mode) or from scratch
if (!is.null(raster_path_override) && !is.null(sites_csv_path)) {
  cat("Using pre-processed data (LHS mode)...\n")
  subset_raster_path <- raster_path_override
  knownsitedf <- read.csv(sites_csv_path)

  # Convert site coordinates from 0-based (numpy) to 1-based (R) indexing.
  # The CSV is written by Python, whose pixel coordinates are 0-based; R's cell
  # coordinates come from rowColFromCell() in getObservedDataPixel() and are
  # 1-based. Without the shift, cells and sites occupy frames offset by (1,1).
  #
  # Only relative cell-to-site distances enter the algorithm, so a uniform
  # offset is harmless within one language: R's Cyprus branch derives sites
  # from rowColFromCell() as well and is self-consistent, as is the 0-based
  # Python path. The offset affects only cross-language comparison, where it
  # reassigns the k-nearest set for cells near a Voronoi boundary
  # (100x100/k=5 fixture: r = 0.99854 without the shift, 1.00000 with it).
  knownsitedf$x <- knownsitedf$x + 1
  knownsitedf$y <- knownsitedf$y + 1

  cat(sprintf("  Raster: %s\n", subset_raster_path))
  cat("  Site coords shifted 0-based -> 1-based to match R's cell indexing\n")
  cat(sprintf("  Sites CSV: %d rows, columns: %s\n",
              nrow(knownsitedf), paste(colnames(knownsitedf), collapse=", ")))
  # Keep ALL sites; lamap() does per-pixel k-nearest selection via orderSites().
  # n_sites = min(maxsites, n_avail) is used only for pre-computing combinations
  # and as the parLamap maxsites argument (how many nearest per pixel to select).
  unique_ids <- sort(unique(knownsitedf$id))
  n_avail <- length(unique_ids)
  n_sites <- min(maxsites, n_avail)
  # Renumber all site IDs to 1..n_avail (parLamap expects sequential integer IDs)
  id_mapping <- setNames(seq_along(unique_ids), unique_ids)
  knownsitedf$id <- sapply(knownsitedf$id, function(id) id_mapping[as.character(id)])
  cat(sprintf("  Using all %d unique sites; selecting %d nearest per pixel\n",
              n_avail, n_sites))
} else if (data_type == "mock") {
  # Generate mock data
  cat("Generating mock raster data...\n")

  set.seed(42)
  # The mock fixture is a fixed synthetic stack; its band names must match
  # make_mock_dataset.py and run_benchmark_{jax,numba}.py so all three
  # harnesses produce the same columns in the same order.
  mock_band_names <- c("dem", "aspect", "slope", "curvature", "water")
  n_bands <- length(mock_band_names)
  # Site COUNT to generate, not k. 0 means "mirror Cyprus" (108), matching the
  # Python harnesses so all three backends default to the same shape.
  n_sites <- if (n_sites_load > 0) n_sites_load else 108

  # For very small rasters, use smaller smoothing kernel
  sigma <- min(10, max(height, width) / 10)

  # Generate smoothed random data
  mock_raster <- array(0, dim = c(height, width, n_bands))
  for (i in 1:n_bands) {
    noise <- matrix(rnorm(height * width), nrow = height, ncol = width)
    # Simple smoothing via averaging neighbors
    smoothed <- noise
    n_iter <- max(1, min(5, as.integer(min(height, width) / 20)))
    for (iter in 1:n_iter) {
      smoothed <- (smoothed +
        rbind(smoothed[-1, ], smoothed[nrow(smoothed), ]) +
        rbind(smoothed[1, ], smoothed[-nrow(smoothed), ]) +
        cbind(smoothed[, -1], smoothed[, ncol(smoothed)]) +
        cbind(smoothed[, 1], smoothed[, -ncol(smoothed)])) / 5
    }
    # Normalize to [0, 100]
    min_val <- min(smoothed)
    max_val <- max(smoothed)
    if (max_val > min_val) {
      normalized <- (smoothed - min_val) / (max_val - min_val)
    } else {
      normalized <- matrix(0, nrow = height, ncol = width)
    }
    mock_raster[, , i] <- round(normalized * 100)
  }

  # Create mock known sites - ensure they're within bounds
  # Use margin proportional to raster size
  margin <- max(5, min(height, width) %/% 10)
  # sample(replace=FALSE) needs one distinct coordinate per site, so a small
  # mock raster cannot hold the default 108. Clamp rather than abort, and use
  # the same rule as the Python harnesses so all three stay aligned.
  max_positions <- min(height - 2 * margin, width - 2 * margin) + 1
  if (n_sites > max_positions) {
    cat(sprintf("  WARNING: %d sites requested but a %dx%d mock raster fits only %d; clamping\n",
                n_sites, height, width, max_positions))
    n_sites <- max_positions
  }
  site_y <- sample(margin:(height - margin), n_sites, replace = FALSE)
  site_x <- sample(margin:(width - margin), n_sites, replace = FALSE)

  knownsite_list <- list()
  site_id <- 1

  for (i in 1:n_sites) {
    sy <- site_y[i]
    sx <- site_x[i]
    # Radius proportional to raster size
    radius <- max(5, min(height, width) %/% 5)

    for (j in 1:40) {
      dy <- sample(-radius:radius, 1)
      dx <- sample(-radius:radius, 1)
      py <- max(1, min(height, sy + dy))
      px <- max(1, min(width, sx + dx))

      values <- as.numeric(mock_raster[py, px, ])
      row_df <- data.frame(id = site_id, x = px, y = py)
      # Column-wise, so the mock fixture follows n_bands rather than a fixed
      # list. mock_band_names matches make_mock_dataset.py's FEATURE_COLS.
      for (b in seq_len(n_bands)) {
        row_df[[mock_band_names[b]]] <- values[b]
      }
      knownsite_list[[length(knownsite_list) + 1]] <- row_df
    }
    site_id <- site_id + 1
  }

  knownsitedf <- do.call(rbind, knownsite_list)

  # Save mock raster
  subset_raster_path <- file.path(output_dir, paste0(config_name, "_multiband.tif"))

  # Create raster stack
  raster_list <- list()
  for (i in 1:n_bands) {
    raster_list[[i]] <- raster(mock_raster[, , i])
  }
  raster_stack <- stack(raster_list)
  extent(raster_stack) <- extent(0, width, 0, height)  # Standard 0-based extent
  crs(raster_stack) <- CRS("+proj=utm +zone=36 +ellps=WGS84 +datum=WGS84 +units=m +no_defs")

  writeRaster(raster_stack, subset_raster_path, format = "GTiff", overwrite = TRUE)

  cat(sprintf("Mock raster saved: %s\n", subset_raster_path))
  cat(sprintf("Known sites: %d unique, %d samples\n", length(unique(knownsitedf$id)), nrow(knownsitedf)))
  cat("\n")

} else if (data_type == "cyprus") {
  # Load Cyprus data. --data-dir wins; otherwise $PYLAMAP_DATA_DIR, else
  # data/cyprus relative to the working directory, as in the Python harnesses.
  data_dir <- if (!is.null(data_dir_override)) data_dir_override else
              Sys.getenv("PYLAMAP_DATA_DIR", unset = "data/cyprus")
  # (feature raster, label subdirectory) per grid, relative to data_dir.
  # Feature names and band count are read from whichever raster is selected.
  grid_table <- list(
    bottom_left       = c("multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif",
                          "nasadem_bottom_left"),
    full              = c("multiband/nasadem/bronze_age_multiband_5band.tif",
                          "nasadem"),
    bottom_left_7band = c("multiband/nasadem_bottom_left/bronze_age_multiband.tif",
                          "nasadem_bottom_left"),
    full_7band        = c("multiband/nasadem/bronze_age_multiband.tif",
                          "nasadem")
  )
  if (is.null(grid_table[[grid]])) {
    stop("Unknown --grid: ", grid, ". Known grids: ",
         paste(names(grid_table), collapse = ", "))
  }
  raster_path <- normalizePath(file.path(data_dir, grid_table[[grid]][1]),
                               mustWork = FALSE)
  label_path  <- file.path(data_dir, "labels", grid_table[[grid]][2],
                           "bronze_age_labels_radius=295_with_ids.tif")

  # Read from the raster rather than assuming the reported window's size, so a
  # grid of any extent works.
  grid_dims   <- raster(raster_path)
  full_height <- nrow(grid_dims)
  full_width  <- ncol(grid_dims)

  if (height < full_height || width < full_width) {
    cat(sprintf("Creating %dx%d subset from Cyprus data (top-right corner)...\n", height, width))

    # Load full 5-band stack to get the proper geographic extent and resolution
    full_stack <- stack(raster_path)
    res_xy     <- res(full_stack)
    full_ext   <- extent(full_stack)

    # Top-right corner in geographic coords:
    # Python uses col_offset = full_width - width (rightmost cols), row_offset = 0 (northernmost rows).
    # In R raster, y increases northward, so northernmost rows = ymax.
    crop_ext <- extent(
      full_ext@xmax - width  * res_xy[1],  # xmin (right edge minus width)
      full_ext@xmax,                        # xmax (right edge)
      full_ext@ymax - height * res_xy[2],  # ymin (top edge minus height)
      full_ext@ymax                         # ymax (top/north edge)
    )
    cat(sprintf("  Crop extent: xmin=%.1f xmax=%.1f ymin=%.1f ymax=%.1f\n",
                crop_ext@xmin, crop_ext@xmax, crop_ext@ymin, crop_ext@ymax))

    # Crop and round all 5 feature bands (rounding is critical for densdf compatibility)
    cropped_stack <- crop(full_stack, crop_ext)
    cropped_stack <- round(cropped_stack)
    subset_raster_path <- file.path(output_dir, paste0(config_name, "_multiband.tif"))
    writeRaster(cropped_stack, subset_raster_path, format = "GTiff", overwrite = TRUE)
    cat(sprintf("  Subset raster saved: %s\n", subset_raster_path))

    full_labels <- raster(label_path)

    if (all_sites) {
      # Tile mode: the crop is a WINDOW OF CELLS on the full island, not a
      # standalone region. Sites are read from the full raster and their
      # pixel coordinates shifted by the same window origin as the cells, so
      # every cell-to-site distance is the one the full run computes. Cropping
      # the labels instead would also discard the sites outside the window
      # (3 of 108 at 300x300), leaving too few to select k nearest from.
      label_raster         <- full_labels
      data_stack_for_sites <- full_stack
      site_col_offset      <- full_width - width
      site_row_offset      <- 0
      cat("  Tile mode: keeping all sites, shifting coords by ",
          sprintf("(col %d, row %d)\n", site_col_offset, site_row_offset))
    } else {
      label_raster         <- crop(full_labels, crop_ext)
      data_stack_for_sites <- cropped_stack
      site_col_offset      <- 0
      site_row_offset      <- 0
    }

  } else {
    subset_raster_path   <- raster_path
    cat("Using full Cyprus raster\n")
    label_raster         <- raster(label_path)
    # Load the full band stack for site feature extraction. The band count is
    # whatever the raster carries, not a fixed 5.
    data_stack_for_sites <- stack(raster_path)
    site_col_offset      <- 0
    site_row_offset      <- 0
  }

  # Feature names come from the raster's own band descriptions, so this matches
  # pylamap.io.read_band_names: the three backends must see the same variables
  # under the same names, in the same order.
  #
  # GDAL band descriptions survive stack() where the raster sets them. Where a band
  # carries none, the raster package substitutes "<file stem>_<n>" while Python
  # substitutes "band_<n>"; the stem-derived form is detected here and replaced
  # so both languages agree on the fallback too.
  n_feature_bands <- nlayers(data_stack_for_sites)
  sanitize_names  <- function(x) {
    x <- tolower(gsub("[^A-Za-z0-9]+", "_", x))
    gsub("^_+|_+$", "", x)
  }
  band_names <- sanitize_names(names(data_stack_for_sites))
  stem       <- sanitize_names(tools::file_path_sans_ext(basename(raster_path)))
  from_stem  <- band_names == paste0(stem, "_", seq_len(n_feature_bands))
  missing    <- band_names == "" | duplicated(band_names) | from_stem
  band_names[missing] <- paste0("band_", which(missing))
  cat(sprintf("Feature bands (%d): %s\n",
              n_feature_bands, paste(band_names, collapse = ", ")))

  # Extract known sites using actual site IDs from the inflated label raster.
  # Each non-zero value in the label raster is an archaeological site ID; many
  # pixels share the same ID because labels are inflated to a 295 m radius.
  # We group pixels by site ID (matching pyLAMAP's LAMAPDataLoader behaviour)
  # and bulk-extract feature values for all pixels of each selected site.
  cat("Loading known sites from Cyprus data...\n")

  label_values     <- getValues(label_raster)
  unique_site_ids  <- sort(unique(label_values[!is.na(label_values) & label_values > 0]))

  if (length(unique_site_ids) == 0) {
    stop("No sites found in label raster. Try a larger region or different location.")
  }

  # FIX (2026-09-01): this used to subset on `maxsites`, so --maxsites 15 both
  # truncated Cyprus to 15 sites AND set k=15 -- making the per-cell k-nearest
  # selection vacuous. lamap() orders ALL loaded sites via orderSites() and
  # takes the k nearest per pixel (see lamap.R:69), which is what the LHS
  # branch above has always done and what the Python harnesses now do too.
  # Subsetting is opt-in via --n-sites and defaults to off.
  n_sites_found   <- if (n_sites_load > 0) min(n_sites_load, length(unique_site_ids))
                     else length(unique_site_ids)
  selected_ids    <- unique_site_ids[1:n_sites_found]
  cat(sprintf("Found %d unique site IDs in region, loading %d (k=%d per pixel)\n",
              length(unique_site_ids), n_sites_found, min(maxsites, n_sites_found)))

  knownsite_list <- list()

  for (i in seq_along(selected_ids)) {
    site_id_val  <- selected_ids[i]
    site_cells   <- which(label_values == site_id_val)

    # Bulk-extract row/col and feature values for all pixels of this site
    rc   <- rowColFromCell(label_raster, site_cells)          # matrix: [row, col]
    # matrix: [n_pixels, n_feature_bands]
    vals <- round(extract(data_stack_for_sites, site_cells))
    if (is.null(vals) || !is.matrix(vals)) {
      vals <- matrix(0L, nrow = length(site_cells), ncol = n_feature_bands)
    }

    # Built column-wise from the band matrix rather than by naming each
    # feature, so any band count loads. Offsets are 0 unless in tile mode,
    # where they put site coordinates in the crop's frame without moving them
    # relative to the cells.
    site_df <- data.frame(
      id = rep(i, nrow(vals)),
      x  = rc[, 2] - site_col_offset,   # col index = x
      y  = rc[, 1] - site_row_offset    # row index = y
    )
    for (b in seq_len(n_feature_bands)) {
      site_df[[band_names[b]]] <- vals[, b]
    }
    knownsite_list[[length(knownsite_list) + 1]] <- site_df
  }

  knownsitedf <- do.call(rbind, knownsite_list)
  cat(sprintf("Loaded %d unique sites, %d samples\n",
              length(unique(knownsitedf$id)), nrow(knownsitedf)))

  if (mask_nodata) {
    # Must match pylamap.utils_common.NODATA_SENTINELS and the drop the two
    # Python harnesses apply, or the three backends build different ECDFs and
    # the equivalence comparison is meaningless. NASADEM encodes sea as the
    # int16 floor -32768 while the file declares -9999, so both are checked,
    # as are non-finite values. On Cyprus this drops 648 of 34,739 samples.
    feat_cols <- band_names
    feat_mat  <- as.matrix(knownsitedf[, feat_cols, drop = FALSE])
    bad <- apply(feat_mat, 1, function(r)
      any(!is.finite(r) | r == -32768 | r == -9999))
    n_dropped <- sum(bad)
    knownsitedf <- knownsitedf[!bad, ]
    cat(sprintf("  Dropped %d site samples on nodata (%.2f%%)\n",
                n_dropped, 100 * n_dropped / length(bad)))
  }

} else {
  stop("Unknown data_type: ", data_type)
}

# Prepare LAMAP inputs
cat("Preparing LAMAP inputs...\n")

# Every column that is not the site id or its coordinates is an environmental
# variable, in the band order they were read in. Matches
# pylamap.utils_common.feature_columns, so the backends agree on both the
# variable set and its order (which is also the ECDF and steps order).
feature_cols <- setdiff(names(knownsitedf), c("id", "x", "y"))
cat(sprintf("Features (%d): %s\n",
            length(feature_cols), paste(feature_cols, collapse = ", ")))

# Apply minmax normalization (to both knownsitedf features and raster)
if (normalization == "minmax") {
  cat("Applying minmax normalization...\n")
  feat_min <- sapply(knownsitedf[, feature_cols], min, na.rm = TRUE)
  feat_max <- sapply(knownsitedf[, feature_cols], max, na.rm = TRUE)
  feat_range <- feat_max - feat_min
  feat_range[feat_range == 0] <- 1  # avoid division by zero

  for (col in feature_cols) {
    knownsitedf[[col]] <- (knownsitedf[[col]] - feat_min[col]) / feat_range[col]
  }

  # Transform raster bands in the same order as feature_cols
  raster_stack <- stack(subset_raster_path)
  for (b in seq_along(feature_cols)) {
    raster_stack[[b]] <- (raster_stack[[b]] - feat_min[b]) / feat_range[b]
  }
  norm_raster_path <- file.path(output_dir, paste0(config_name, "_multiband.tif"))
  writeRaster(raster_stack, norm_raster_path, format = "GTiff", overwrite = TRUE)
  subset_raster_path <- norm_raster_path
  cat(sprintf("  Normalized raster saved: %s\n", subset_raster_path))
}

# Apply PCA (fit on training features, rotate raster bands)
if (pca_components > 0) {
  cat(sprintf("Applying PCA (%d components)...\n", pca_components))
  pca_fit <- prcomp(knownsitedf[, feature_cols], center = TRUE, scale. = FALSE)

  # Transform training features
  pca_scores <- predict(pca_fit, knownsitedf[, feature_cols])[, seq_len(pca_components), drop = FALSE]
  pca_feat_cols <- paste0("pc", seq_len(pca_components))
  pca_df <- as.data.frame(pca_scores)
  colnames(pca_df) <- pca_feat_cols
  knownsitedf <- cbind(knownsitedf[, c("id", "x", "y")], pca_df)
  feature_cols <- pca_feat_cols

  # Transform raster bands
  raster_stack <- stack(subset_raster_path)
  raster_mat <- getValues(raster_stack)  # (n_pixels x n_bands)
  valid_mask <- complete.cases(raster_mat)
  pca_raster_mat <- matrix(NA_real_, nrow = nrow(raster_mat), ncol = pca_components)
  pca_raster_mat[valid_mask, ] <- predict(pca_fit, raster_mat[valid_mask, , drop = FALSE])[, seq_len(pca_components), drop = FALSE]

  pca_raster_list <- lapply(seq_len(pca_components), function(k) {
    r <- raster(extent(raster_stack), nrow = nrow(raster_stack), ncol = ncol(raster_stack),
                crs = projection(raster_stack))
    values(r) <- pca_raster_mat[, k]
    r
  })
  pca_raster_stack <- stack(pca_raster_list)
  pca_raster_path <- file.path(output_dir, paste0(config_name, "_pca_multiband.tif"))
  writeRaster(pca_raster_stack, pca_raster_path, format = "GTiff", overwrite = TRUE)
  subset_raster_path <- pca_raster_path
  cat(sprintf("  PCA raster saved: %s\n", subset_raster_path))
}

# Compute steps: use explicit override if provided (LHS mode), otherwise compute from std
if (!is.null(steps_vec_override)) {
  steps_vec <- steps_vec_override
  cat(sprintf("Steps (override): %s\n", paste(sprintf("%.4g", steps_vec), collapse = ", ")))
} else {
  steps_vec <- sapply(knownsitedf[, feature_cols], function(x) {
    std_val <- sd(x, na.rm = TRUE)
    max(1, round(std_val))
  })
  steps_vec <- pmax(1, round(steps_vec * steps_scalar))
  cat(sprintf("Steps scalar: %.4f\n", steps_scalar))
  cat(sprintf("Steps: %s\n", paste(sprintf("%s=%.4g", feature_cols, steps_vec), collapse = ", ")))
}

# Prepare knownsite PCDFs
# TIMER STARTS HERE, not at parLamap. Both Python backends build the ECDFs
# inside their timed region on every repeat (par_lamap_numba via
# known_site_pcdfs_numba, par_lamap_jax via build_lamap_context), so R must
# include knownsitePcdfs, prepCombinations -- O(2^k), 32,767 matrices at k=15
# -- and the clusterExport that ships them to every worker. Timing only
# parLamap excluded all of it and biased the comparison toward R.
start_time <- Sys.time()

cat("Building knownsite PCDFs...\n")
knownsite_coords <- knownsiteCoords(knownsitedf)
# Convert to dataframe with proper column names (knownsiteCoords returns a matrix)
knownsite_coords <- as.data.frame(knownsite_coords)
colnames(knownsite_coords) <- c("id", "x", "y")
knownsite_pcdfs <- knownsitePcdfs(knownsitedf)
n_avail_pcdfs <- length(knownsite_pcdfs)   # total unique sites with PCDFs
n_sites <- min(maxsites, n_avail_pcdfs)    # nearest sites to use per pixel
cat(sprintf("  %d sites available, using %d nearest per pixel\n", n_avail_pcdfs, n_sites))
cat("\n")

# Pre-compute combinations
cat("Pre-computing combinations...\n")
combinations <- prepCombinations(n_sites)
cat("  Done\n")
cat("\n")

# Set up SNOW cluster
cat(sprintf("Setting up SNOW cluster with %d workers...\n", workers))
cl <- makeCluster(workers, type = "SOCK")

# Export required objects to cluster
clusterExport(cl, c(
  "knownsite_coords", "knownsite_pcdfs", "steps_vec",
  "lamap", "jdensity", "multicdf", "unionIndependent",
  "orderSites", "weight", "w_uniform", "w_exponential",
  "findOverlap", "prepCombinations",
  "getObservedData", "getObservedDataPixel", "parLamapCaller",
  "pcdf", "densdf", "pdfIntegral", "numericFactorLevels",
  "combinations", "n_sites", "interpolate"
), envir = environment())

clusterEvalQ(cl, library(raster))
cat(sprintf("SNOW cluster ready: %d workers\n", workers))
cat("\n")

# Resolve weightfun and weightparams
if (weightfun_str == "none") {
  weightfun_r <- NULL
  weightparams_r <- NULL
} else if (weightfun_str == "uniform") {
  weightfun_r <- "uniform"
  weightparams_r <- c(weight_param)  # max distance threshold
} else if (weightfun_str == "exponential") {
  weightfun_r <- "exponential"
  weightparams_r <- c(weight_param, NA)  # rate lambda; NA = auto max_dist
}

# Run LAMAP
cat(sprintf("Running parLamap on %dx%d raster...\n", height, width))
cat(sprintf("  interpolate: %s\n", interpolate))
cat(sprintf("  weightfun:   %s\n", weightfun_str))
cat(sprintf("  nosupport:   0\n"))
cat(sprintf("  maxsites:    %d\n", n_sites))
if (!is.null(rows)) {
  cat(sprintf("  rows:        %d-%d\n", rows[1], rows[2]))
}
cat("\n")

# kernel_seconds covers parLamap alone: the per-cell work whose cost grows
# with k. runtime_seconds (above) is the end-to-end figure the runtime table
# reports; the difference is setup, which does not depend on the cell count.
kernel_start <- Sys.time()
result <- parLamap(
  cluster_object = cl,
  rasterpath = subset_raster_path,
  outputpath = output_path,
  knownsite_pcdfs = knownsite_pcdfs,
  knownsite_coords = knownsite_coords,
  steps = steps_vec,
  maxsites = n_sites,
  weightfun = weightfun_r,
  weightparams = weightparams_r,
  combinations = combinations,
  nosupport = 0,
  partial = TRUE,
  interpolate = interpolate,
  rows = rows
)

kernel_seconds <- as.numeric(difftime(Sys.time(), kernel_start, units = "secs"))

stopCluster(cl)

end_time <- Sys.time()
runtime <- as.numeric(difftime(end_time, start_time, units = "secs"))

# Load output and compute statistics
cat("Computing output statistics...\n")
output_raster <- raster(output_path)
vals <- getValues(output_raster)
valid_vals <- vals[!is.na(vals) & is.finite(vals)]
nonzero <- valid_vals[valid_vals > 0]

cat(sprintf("\nOutput statistics:\n"))
cat(sprintf("  Valid pixels: %d\n", length(valid_vals)))
cat(sprintf("  Non-zero:     %d (%.2f%%)\n", length(nonzero), 100 * length(nonzero) / max(length(valid_vals), 1)))
cat(sprintf("  Min/Max:      %.6f / %.6f\n", if (length(valid_vals) > 0) min(valid_vals) else NA, if (length(valid_vals) > 0) max(valid_vals) else NA))
cat(sprintf("  Runtime:      %.2f sec\n", runtime))
cat(sprintf("  Pixels/sec:   %.0f\n", (height * width) / runtime))
cat(sprintf("  Saved:        %s\n", output_path))
cat("\n")

# Write JSON (manually since base R doesn't have jsonlite always available)
json_content <- sprintf('{
  "config": "%s",
  "data_type": "%s",
  "height": %d,
  "width": %d,
  "total_pixels": %d,
  "maxsites": %d,
  "unique_sites": %d,
  "samples": %d,
  "workers": %d,
  "interpolate": %s,
  "weightfun": "%s",
  "weight_param": %.6f,
  "steps_scalar": %.6f,
  "normalization": "%s",
  "pca_components": %d,
  "runtime_seconds": %.6f,
  "kernel_seconds": %.6f,
  "pixels_per_second": %.2f,
  "surface_min": %s,
  "surface_max": %s,
  "valid_pixels": %d,
  "nonzero_pixels": %d,
  "nonzero_pct": %.4f,
  "output_path": "%s",
  "timestamp": "%s"
}',
  config_name,
  data_type,
  height,
  width,
  height * width,
  maxsites,
  n_sites,
  nrow(knownsitedf),
  workers,
  tolower(as.character(interpolate)),
  weightfun_str,
  weight_param,
  steps_scalar,
  normalization,
  pca_components,
  runtime,
  kernel_seconds,
  (height * width) / runtime,
  if (length(valid_vals) == 0 || is.na(min(valid_vals))) "null" else sprintf("%.8f", min(valid_vals)),
  if (length(valid_vals) == 0 || is.na(max(valid_vals))) "null" else sprintf("%.8f", max(valid_vals)),
  length(valid_vals),
  length(nonzero),
  100 * length(nonzero) / max(length(valid_vals), 1),
  output_path,
  format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
)

writeLines(json_content, json_path)

cat(sprintf("Results saved: %s\n", json_path))
cat("\n")
cat("========================================\n")
cat("Benchmark Complete\n")
cat("========================================\n")
