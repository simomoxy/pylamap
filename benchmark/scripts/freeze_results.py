#!/usr/bin/env python3
"""
Build the frozen result set the paper's tables, figures and numbers read, and
the Zenodo deposit made from it.

Copies from the working results/ directory exactly the files the paper uses
into PATTERNS/frozen_results/, under stable top-level names, and writes
MANIFEST.sha256 over every file. The table generators, figure scripts and
number checks read from there, so the paper is built from this set.

With --deposit DIR it also writes the deposit: the frozen set without any
Sagalassos result, with its own manifest. The notebooks and the public copies
of the generators and checks run on the deposit.

Inner directory and file names are kept as the runs wrote them: they mirror
the columns of the result tables (protocol, dataset, period, modality) and the
readers locate files by them.

SAGALASSOS
----------
The Sagalassos site locations are protected. The frozen set is private and
holds the Sagalassos results the paper's tables need, fold files included.
The deposit holds none of them: no file under a Sagalassos path, and no
Sagalassos row in the summary tables that mix the two landscapes. Site tables
and input rasters are copied for neither landscape.

INPUT METADATA
--------------
For every cross-validation input raster, inputs_metadata/ records its grid,
resolution, CRS, land-cell count, band names and tags (e.g. the principal
components' explained variance), without pixel values, and the scene metadata
of both Landsat composites. The quoted grid sizes, land-cell counts, scene
counts and variance shares are checked against these.

LEFT OUT
--------
Cross-validation input rasters (rebuilt for Cyprus by build_cyprus_inputs.py),
k-sweep, timing and band surfaces (only their timings are reported), and
benchmark logs.

Usage:
    python benchmark/scripts/freeze_results.py [--results results] \\
        [--output PATTERNS/frozen_results] [--deposit DIR]
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROTECTED = "sagalassos"
# Summary tables that hold rows of both landscapes, and the column naming it.
MIXED = {"cross_validation/stats_k20_vs_all.csv": "landscape",
         "cross_validation/table_main_tests.csv": "area",
         "cross_validation/table_main_tests_landscape.csv": "area",
         "reference_models/summary.csv": "dataset",
         "reference_models/summary_tests.csv": "dataset"}

# (source glob under --results, destination directory under --output, relative-to)
# The destination keeps each file's path relative to "relative-to".
RULES = [
    # Cross-validation, Table 1 and Tables S2-S3
    ("cv_v2/*/*/cv_results.csv", "cross_validation", "cv_v2"),
    ("cv_v2/*/*/folds_*.csv", "cross_validation", "cv_v2"),
    ("cv_v2/stats_k20_vs_all.csv", "cross_validation", "cv_v2"),
    # Landsat band comparison, Table S4
    ("cv_bands_v2/*/cv_results.csv", "landsat_bands", "cv_bands_v2"),
    ("cv_bands_v2/*/folds_*.csv", "landsat_bands", "cv_bands_v2"),
    # Reference models and gain, Tables 3 and S5
    ("cv_baselines/*/*/baseline_results.csv", "reference_models", "cv_baselines"),
    ("cv_baselines/summary*.csv", "reference_models", "cv_baselines"),
    # Equivalence to R, Figure 3
    ("benchmark/lhs_equivalence*/*", "equivalence", "benchmark"),
    # Numba against JAX on the study window beyond k = 20
    ("benchmark/backend_surfaces/*", "backend_surfaces", "benchmark/backend_surfaces"),
    # Runtime against k, the k-sweep figure and the R estimates
    ("ksweep/*/ksweep_results.*", "runtime/k_sweep", "ksweep"),
    ("ksweep/jax/jax/*_result.json", "runtime/k_sweep", "ksweep"),
    ("ksweep/r_estimates.json", "runtime/k_sweep", "ksweep"),
    ("benchmark/ksweep/r_k22/ksweep_results.*", "runtime/r_tile_first_run", "benchmark/ksweep"),
    # Numba on the study window against threads
    ("benchmark/timing/numba/*_result.json", "runtime/numba_window", "benchmark/timing/numba"),
    # Runtime against the band set, Table S6
    ("benchmark/bands/*/band_timing.csv", "runtime/bands", "benchmark/bands"),
    # Whole island, Figure 2
    ("benchmark/full_island/*_result.json", "runtime/island", "benchmark/full_island"),
    # Memory
    ("memory/*/memory_results.csv", "memory", "memory"),
]

ISLAND_SURFACE = ("benchmark/full_island/cyprus_full_4847x8101_sites576_k15_jax_none_floor_jax_fullrun.tif",
                  "surfaces/cyprus_island_k15.tif")

# R on the study window at k = 15, 16 workers: the five runs that finished, in
# the order they finished. Two campaigns wrote them under different names.
R_WINDOW_RUNS = [
    "timing/r/cyprus_2424x2025_sitesall_k15_w16_rep1_r_result.json",
    "timing/r/cyprus_2424x2025_sitesall_k15_w16_rep5_r_result.json",
    "timing/r/cyprus_2424x2025_sitesall_k15_w16_rep4_r_result.json",
    "benchmark/timing_r120/r/cyprus_2424x2025_sitesall_k15_w16_rep2_r_result.json",
    "benchmark/timing_r120/r/cyprus_2424x2025_sitesall_k15_w16_rep1_r_result.json",
]

# Scene metadata of the Landsat composites, relative to --data.
COMPOSITES = {
    "cyprus": "cyprus/multiband/nasadem_bottom_left/landsat_sr_median_jjas_2020_2024.json",
    "sagalassos": "sagalassos/features/landsat_sr_median_jjas_2020_2024.json",
}

ENVIRONMENT = {
    "reference_models": {"elapid": "1.0.4", "scikit-learn": "1.9.1",
                         "note": "versions on the cluster that ran run_baselines.py"},
}


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def r_window(results: Path, out: Path) -> None:
    rows = []
    for i, rel in enumerate(R_WINDOW_RUNS, start=1):
        src = results / rel
        copy(src, out / f"run_{i}.json")
        d = json.loads(src.read_text())
        rows.append(dict(run=i, finished=d["timestamp"], workers=d["workers"],
                         maxsites=d["maxsites"], valid_pixels=d["valid_pixels"],
                         runtime_hours=round(d["runtime_seconds"] / 3600, 2),
                         source=rel))
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


def input_metadata(results: Path, data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for tif in sorted(results.glob("cv_v2/*/*/inputs/*.tif")) + sorted(
            results.glob("cv_bands_v2/*/inputs/*.tif")):
        dst = out / f"{tif.stem}.json"
        if dst.exists():
            continue
        with rasterio.open(tif) as src:
            land = np.isfinite(src.read()).all(axis=0)
            meta = dict(height=src.height, width=src.width, resolution=list(src.res),
                        crs=str(src.crs), land_cells=int(land.sum()),
                        bands=list(src.descriptions), tags=src.tags())
        dst.write_text(json.dumps(meta, indent=2) + "\n")
    for area, rel in COMPOSITES.items():
        copy(data / rel, out / f"{area}_landsat_composite.json")


def holm_tables(cv: Path) -> None:
    """Table 1's adjusted p over all eight cells, as scored in the paper and
    against the whole landscape, for readers of a deposit without Sagalassos."""
    from check_numbers_cv import load_landscape_scored
    from cv_summary import distinct, load
    from table_main import cells
    df, _ = load(cv)
    for frame, name in ((distinct(df, cv), "table_main_tests.csv"),
                        (load_landscape_scored(cv), "table_main_tests_landscape.csv")):
        keep = ["modality", "area", "task", "p", "p_holm"]
        pd.DataFrame(cells(frame, cv))[keep].to_csv(cv / name, index=False)


def manifest(root: Path) -> int:
    lines = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        if rel in ("MANIFEST.sha256", "README.md"):
            continue
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {rel}")
    (root / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return len(lines)


def deposit(frozen: Path, out: Path) -> int:
    """The frozen set without any Sagalassos result."""
    if out.exists():
        shutil.rmtree(out)
    for f in sorted(p for p in frozen.rglob("*") if p.is_file()):
        rel = f.relative_to(frozen).as_posix()
        if PROTECTED in rel.lower() or rel == "MANIFEST.sha256":
            continue
        if rel in MIXED:
            d = pd.read_csv(f)
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            d[d[MIXED[rel]] != PROTECTED].to_csv(out / rel, index=False)
        else:
            copy(f, out / rel)
    # A Sagalassos value anywhere else would be a leak; the README only names it.
    for f in out.rglob("*"):
        if f.is_file() and f.name != "README.md" and f.suffix in (".csv", ".json"):
            if PROTECTED in f.read_text(errors="ignore").lower():
                raise SystemExit(f"Sagalassos content left in the deposit: {f}")
    return manifest(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("../data"),
                   help="data root holding the Landsat composites' metadata")
    p.add_argument("--output", type=Path, default=Path("PATTERNS/frozen_results"))
    p.add_argument("--deposit", type=Path, default=None,
                   help="also write the Zenodo deposit, without Sagalassos, here")
    a = p.parse_args()

    # Everything but the hand-written README is rebuilt from scratch.
    if a.output.exists():
        for child in a.output.iterdir():
            if child.name != "README.md":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    a.output.mkdir(parents=True, exist_ok=True)

    for pattern, dest, base in RULES:
        matches = sorted(f for f in a.results.glob(pattern) if f.is_file())
        if not matches:
            raise SystemExit(f"no file matches {pattern}")
        for src in matches:
            copy(src, a.output / dest / src.relative_to(a.results / base))

    src, dst = ISLAND_SURFACE
    copy(a.results / src, a.output / dst)
    r_window(a.results, a.output / "runtime/r_window")
    input_metadata(a.results, a.data, a.output / "inputs_metadata")
    holm_tables(a.output / "cross_validation")
    env = a.output / "environment"
    env.mkdir(exist_ok=True)
    (env / "versions.json").write_text(json.dumps(ENVIRONMENT, indent=2) + "\n")

    n = manifest(a.output)
    size = sum(f.stat().st_size for f in a.output.rglob("*") if f.is_file())
    print(f"{n} files, {size / 2**20:.0f} MB -> {a.output}")
    if a.deposit:
        n = deposit(a.output, a.deposit)
        size = sum(f.stat().st_size for f in a.deposit.rglob("*") if f.is_file())
        print(f"{n} files, {size / 2**20:.0f} MB -> {a.deposit} (deposit)")


if __name__ == "__main__":
    main()
