#!/usr/bin/env python3
#
# Assemble a LAMAP feature stack from per-band GeoTIFFs.
#
# The stack is the contract between the three backends: they all read this one
# file, so the band set, the band ORDER and any scaling applied to a band have
# to be decided here rather than inside any single backend. R computes its own
# steps from the raster it reads (run_benchmark.R: max(1, round(sd))), so a
# factor applied in a Python loader alone would make the backends integrate
# different windows and break equivalence.
#
# Why scaling belongs here:
#   LAMAP's ECDF lives on a contiguous integer grid, and the floor-based path
#   integrates over `observed +/- max(1, round(sd))`. A band whose sd is below
#   ~0.5 in its native units therefore has its window clamped to +/-1 -- wider
#   than the data's own spread -- and returns nearly the same probability at
#   every cell, contributing a constant factor rather than discriminating.
#   Multiplying the band moves it onto a range where one integer is a
#   meaningful increment. This is a statement about the units a band is
#   delivered in, not a change to the algorithm.
#
# The applied factors are written into the GeoTIFF's metadata and a sidecar
# JSON, because a surface cannot be reproduced without them.
#
# Usage:
#   python benchmark/scripts/build_feature_stack.py \
#       --features-dir data/cyprus/features/nasadem_bottom_left \
#       --output       data/cyprus/multiband/nasadem_bottom_left/bronze_age_multiband_5band.tif
#
#   # inspect what scaling a band would need, without writing anything
#   python benchmark/scripts/build_feature_stack.py --features-dir DIR --dry-run
# ------------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio

PROJECT_DIR = Path(__file__).parent.parent.parent
# src layout: pylamap lives under src/
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR))

from pylamap.utils_common import nodata_mask, suggest_feature_scale

# The canonical covariate set and its order.
#
# twi_Dinf and log1p_flow_accum_D8 are deliberately absent. LAMAP multiplies
# per-band probabilities under an assumption of conditional independence, and
# twi = ln(flow_accum / tan(slope)) is a deterministic function of two bands
# that would already be in the stack, so including it re-multiplies evidence
# already counted. log1p_flow_accum_D8 is dropped for parsimony rather than
# redundancy (measured r = -0.15 against dist_to_drainage_m, so it does carry
# separate information): D8 flow accumulation is spiky by construction and
# dist_to_drainage_m is the smoothed, directly interpretable form of the same
# hydrological signal.
#
# Band order is the variable order of the ECDFs, the steps vector and the LUT
# axis, so changing it changes every surface.
CANONICAL_BANDS = [
    "dem",
    "slope",
    "aspect",
    "curvature",
    "dist_to_drainage_m",
]

# Multipliers applied before the stack is written.
#
# curvature: sd on the Cyprus bottom-left tile is 0.219, which max(1, round(sd))
# clamps to a step of 1 -- an integration window 4.6x the band's own spread,
# leaving 86.3% of land cells in a single one of its 12 integer levels. At x100
# the window is 1.01 sd across 633 levels and 5.2% in the modal bin. This is a
# consumption-side scaling, chosen so one integer is a meaningful increment;
# it is not a reinstatement of the cell-size defect that inflated the earlier
# curvature raster by a similar factor for a different reason.
CANONICAL_SCALES = {
    "curvature": 100.0,
}


def parse_args():
    p = argparse.ArgumentParser(description="Build a LAMAP feature stack")
    p.add_argument("--features-dir", required=True,
                   help="Directory of per-band GeoTIFFs, one band each")
    p.add_argument("--output", default=None,
                   help="Output multiband GeoTIFF (omit with --dry-run)")
    p.add_argument("--bands", default=",".join(CANONICAL_BANDS),
                   help="Comma-separated band names, in the order they should "
                        "be stacked. Each must exist as <name>.tif in "
                        "--features-dir. Order is significant.")
    p.add_argument("--scales", default=None,
                   help="Comma-separated name=factor overrides, e.g. "
                        "'curvature=100,twi_Dinf=10'. Defaults to the "
                        "canonical scales; pass '' for none.")
    p.add_argument("--dry-run", action="store_true",
                   help="Report each band's step resolution and the factor it "
                        "would need, and write nothing.")
    return p.parse_args()


def _band_report(values: np.ndarray, scale: float) -> dict:
    """Step resolution for one band at a given scale, over its valid cells."""
    valid = values[~nodata_mask(values)] * scale
    if valid.size < 2:
        return {}
    sd = float(np.std(valid, ddof=1))
    step = max(1.0, round(sd))
    levels, counts = np.unique(np.round(valid), return_counts=True)
    return {
        "scale": scale,
        "sd": sd,
        "step": step,
        "window_sd_ratio": step / sd if sd > 0 else float("inf"),
        "n_levels": int(levels.size),
        "modal_bin_fraction": float(counts.max() / counts.sum()),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "suggested_scale": int(suggest_feature_scale(sd)),
    }


def main() -> int:
    args = parse_args()
    features_dir = Path(args.features_dir)
    band_names = [b.strip() for b in args.bands.split(",") if b.strip()]

    if args.scales is None:
        scales = dict(CANONICAL_SCALES)
    elif args.scales.strip() == "":
        scales = {}
    else:
        scales = {}
        for item in args.scales.split(","):
            name, _, factor = item.partition("=")
            scales[name.strip()] = float(factor)

    unknown = set(scales) - set(band_names)
    if unknown:
        raise SystemExit(f"ERROR: --scales names bands not being stacked: {sorted(unknown)}")

    paths = [features_dir / f"{name}.tif" for name in band_names]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(
            "ERROR: missing band file(s):\n" +
            "\n".join(f"  {p}" for p in missing) +
            f"\nAvailable in {features_dir}:\n" +
            "\n".join(f"  {p.name}" for p in sorted(features_dir.glob('*.tif')))
        )

    # Every band must sit on the same grid, or a stacked cell would mix
    # locations.
    with rasterio.open(paths[0]) as src:
        profile = src.profile.copy()
        ref = (src.height, src.width, src.transform, src.crs)
    for p in paths[1:]:
        with rasterio.open(p) as src:
            if (src.height, src.width, src.transform, src.crs) != ref:
                raise SystemExit(
                    f"ERROR: {p.name} is not on the same grid as {paths[0].name} "
                    f"({src.height}x{src.width} vs {ref[0]}x{ref[1]})"
                )

    print(f"Stacking {len(band_names)} band(s) from {features_dir}")
    print(f"  grid: {ref[0]}x{ref[1]}  crs: {ref[3]}")

    data = np.empty((len(band_names), ref[0], ref[1]), dtype=np.float32)
    report = {}
    for i, (name, path) in enumerate(zip(band_names, paths)):
        with rasterio.open(path) as src:
            band = src.read(1).astype(np.float64)
        scale = float(scales.get(name, 1.0))
        before = _band_report(band, 1.0)
        after = _band_report(band, scale)
        report[name] = {"band_index": i + 1, "unscaled": before, "applied": after}
        data[i] = (band * scale).astype(np.float32)

        flag = ""
        if after and after["window_sd_ratio"] > 1.5:
            flag = f"  <-- window {after['window_sd_ratio']:.1f}x sd, " \
                   f"consider x{after['suggested_scale']}"
        print(f"  [{i + 1}] {name:<22} x{scale:<7g} "
              f"levels={after.get('n_levels', 0):<6d} "
              f"step={after.get('step', 0):<6.0f} "
              f"win/sd={after.get('window_sd_ratio', 0):.2f} "
              f"modal={100 * after.get('modal_bin_fraction', 0):.1f}%{flag}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0
    if not args.output:
        raise SystemExit("ERROR: --output is required unless --dry-run is given")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    profile.update(count=len(band_names), dtype="float32", nodata=np.nan)
    scales_applied = {n: float(scales.get(n, 1.0)) for n in band_names}
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = tuple(band_names)
        # Recorded in the file itself: a surface cannot be reproduced without
        # knowing which factors were applied.
        dst.update_tags(
            lamap_band_order=",".join(band_names),
            lamap_feature_scales=json.dumps(scales_applied),
            lamap_built_utc=datetime.now(timezone.utc).isoformat(),
            lamap_source_dir=str(features_dir),
        )

    sidecar = out.with_suffix(".json")
    with open(sidecar, "w") as f:
        json.dump({
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "generator": "benchmark/scripts/build_feature_stack.py",
            "source_dir": str(features_dir),
            "band_order": band_names,
            "feature_scales": scales_applied,
            "grid": {"height": ref[0], "width": ref[1], "crs": str(ref[3])},
            "step_resolution": report,
        }, f, indent=2)

    print(f"\nWrote {out}")
    print(f"      {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
