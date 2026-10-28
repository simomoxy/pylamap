#!/usr/bin/env python3
"""Cloud-masked median Landsat 8/9 surface-reflectance composite, reprojected ONTO a DEM grid.

WHY A COMPOSITE. The stacks this replaces were single scenes. On Cyprus the scene covered 61% of the
bottom_left land cells (nothing east of column 1,668; 21 of 167 Hellenistic sites outside it), its
eighth band covered 12%, every band was min-max stretched to [0, 1] within that one scene, and no
cloud mask was applied. The Sagalassos stack carries no band names, and its ninth band (range
0-5,142) is not identifiable as reflectance. A median over many cloud-masked acquisitions from
several WRS-2 paths covers the whole grid, and fixed physical units make the two areas comparable.

WHAT IS COMPUTED
  Collection    Landsat Collection 2 Level-2 (`landsat-c2-l2`, Microsoft Planetary Computer STAC),
                Landsat 8 and 9 OLI only, so all seven bands exist for every scene.
  Bands         SR_B1..SR_B7: coastal, blue, green, red, nir08, swir16, swir22.
  Units         surface reflectance = DN * 0.0000275 - 0.2 (USGS C2 L2 scale and offset), float32.
  Pixel mask    QA_PIXEL bits 0-5 must all be clear: fill, dilated cloud, cirrus, cloud, cloud
                shadow, snow. Saturated pixels (QA_RADSAT != 0) are also dropped.
  Composite     per-pixel, per-band median over the clear observations.
  Resampling    bilinear for reflectance, nearest for the QA bands, onto the reference grid.

⚠️ ASSUMPTIONS, stated before use.
  L1  The composite is MODERN (default 2020-2024). Like land cover, it describes today's surface;
      using it as a covariate for ancient site location is a declared substitution.
  L2  Default months are June-September: the dry season has the fewest clouds and the most
      exposed soil. A wet-season composite would measure vegetation more than soil.
  L3  The median is taken per band independently, so a composite pixel need not equal any one
      acquisition's spectrum.

Reproduce:
    python -m preprocessing.landsat_composite --ref <grid.tif> --out <stack.tif>
On a Python whose OpenSSL does not use the system store (python.org builds on macOS, or behind a
TLS-inspecting network), point both urllib and GDAL's curl at it:
    SSL_CERT_FILE=/etc/ssl/cert.pem CURL_CA_BUNDLE=/etc/ssl/cert.pem python -m ...

Outputs:
  <stack.tif>                 float32, 7 bands, NaN where no clear observation, band descriptions
                              SR_B1_coastal ... SR_B7_swir22
  <stack>_clear_count.tif     uint16, number of clear observations per cell (kept out of the feature
                              stack: a QA layer inside a feature stack is how band 9 happened)
  <stack>.json                scene ids, dates, cloud cover, rules, coverage, preprocessing commit
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

import numpy as np
import rasterio
import rasterio.errors
from rasterio.warp import Resampling, reproject, transform_bounds

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
BANDS = [("coastal", "SR_B1_coastal"), ("blue", "SR_B2_blue"), ("green", "SR_B3_green"),
         ("red", "SR_B4_red"), ("nir08", "SR_B5_nir08"), ("swir16", "SR_B6_swir16"),
         ("swir22", "SR_B7_swir22")]
SCALE, OFFSET = 0.0000275, -0.2
QA_REJECT = 0b111111          # QA_PIXEL bits 0-5: fill, dilated cloud, cirrus, cloud, shadow, snow


def ref_grid(ref):
    with rasterio.open(ref) as r:
        return dict(crs=r.crs, transform=r.transform, H=r.height, W=r.width, bounds=r.bounds,
                    land=np.isfinite(r.read(1)) if r.nodata is None or np.isnan(r.nodata)
                    else r.read(1) != r.nodata)


def fetch_json(url, body=None, tries=6):
    """GET (or POST body) and parse JSON, retrying on rate limits and gateway errors."""
    for attempt in range(tries):
        req = urllib.request.Request(
            url, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(min(60, 2 ** attempt * 3))


def search(bbox, start, end, months, max_cloud):
    """Every Landsat 8/9 C2 L2 item over bbox in the date range and months, all pages."""
    body = {"collections": ["landsat-c2-l2"], "bbox": bbox, "datetime": f"{start}/{end}",
            "query": {"eo:cloud_cover": {"lt": max_cloud},
                      "platform": {"in": ["landsat-8", "landsat-9"]}},
            "limit": 250}
    items, page = [], fetch_json(STAC, body)
    while True:
        items += page["features"]
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        page = fetch_json(nxt["href"], nxt.get("body", body))
    keep = [it for it in items if int(it["properties"]["datetime"][5:7]) in months]
    return sorted(keep, key=lambda it: it["properties"]["eo:cloud_cover"])


_token = {"value": None, "expires": 0.0}


def sign(href):
    """Append the collection's SAS token, fetched once and renewed before it expires."""
    if time.time() > _token["expires"]:
        t = fetch_json(TOKEN)
        expiry = datetime.fromisoformat(t["msft:expiry"].replace("Z", "+00:00")).timestamp()
        _token.update(value=t["token"], expires=expiry - 300)
    return f"{href}?{_token['value']}"


def reproj(href, g, resampling, dtype, tries=4):
    """Band 1 of a remote COG on the reference grid; cells it does not cover stay 0."""
    for attempt in range(tries):
        dst = np.zeros((g["H"], g["W"]), dtype)
        try:
            with rasterio.open(f"/vsicurl/{sign(href)}") as src:
                reproject(source=rasterio.band(src, 1), destination=dst,
                          src_transform=src.transform, src_crs=src.crs,
                          dst_transform=g["transform"], dst_crs=g["crs"],
                          resampling=resampling, src_nodata=0, dst_nodata=0)
            return dst
        except rasterio.errors.RasterioError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt * 5)


def clear_mask(item, g):
    """True where the scene has a clear, unsaturated observation on the grid."""
    qa = reproj(item["assets"]["qa_pixel"]["href"], g, Resampling.nearest, np.uint16)
    sat = reproj(item["assets"]["qa_radsat"]["href"], g, Resampling.nearest, np.uint16)
    return (qa != 0) & ((qa & QA_REJECT) == 0) & (sat == 0)


def preprocessing_commit():
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference grid GeoTIFF (a terrain stack)")
    ap.add_argument("--out", required=True, help="output GeoTIFF path for the 7-band composite")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--months", type=int, nargs="+", default=[6, 7, 8, 9])
    ap.add_argument("--max-scene-cloud", type=float, default=60.0,
                    help="scene-level cloud cover limit in %%; pixels are masked by QA regardless")
    ap.add_argument("--max-scenes-per-tile", type=int, default=15,
                    help="use at most this many scenes per WRS-2 path/row, least cloudy first; "
                         "a global cap would favour whichever path/row is clearest and leave "
                         "the others' part of the grid thinly observed")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    g = ref_grid(a.ref)
    ll = transform_bounds(g["crs"], "EPSG:4326", *g["bounds"])
    print(f"ref grid {g['H']}x{g['W']} {g['crs']} | lon/lat bbox {tuple(round(x, 3) for x in ll)}")

    found = search(list(ll), a.start, a.end, set(a.months), a.max_scene_cloud)
    per_tile, items = {}, []
    for it in found:                                # already least cloudy first
        tile = (it["properties"].get("landsat:wrs_path"), it["properties"].get("landsat:wrs_row"))
        if per_tile.get(tile, 0) < a.max_scenes_per_tile:
            per_tile[tile] = per_tile.get(tile, 0) + 1
            items.append(it)
    if not items:
        raise RuntimeError("no Landsat 8/9 scenes match; widen --start/--end, --months or "
                           "--max-scene-cloud")
    print(f"{len(items)} of {len(found)} scenes, months {a.months}, {a.start}..{a.end}, "
          f"per path/row: {per_tile}")

    # Clear masks first: they decide which scenes contribute anywhere on the grid.
    masks, used, failed = [], [], []
    for it in items:
        try:
            m = clear_mask(it, g)
        except Exception as e:                     # recorded, and fatal if most scenes fail
            failed.append(dict(id=it["id"], error=str(e)[:200]))
            print(f"  ! {it['id']}: {e}")
            continue
        if m.any():
            masks.append(m)
            used.append(it)
            print(f"  + {it['id']}  cloud {it['properties']['eo:cloud_cover']:5.1f}%  "
                  f"clear on {100 * (m & g['land']).sum() / g['land'].sum():5.1f}% of land")
    if len(failed) > len(items) / 2:
        raise RuntimeError(f"{len(failed)} of {len(items)} scenes failed to read; not writing a "
                           f"composite from the remainder")
    clear = np.stack(masks)
    count = clear.sum(axis=0).astype(np.uint16)

    composite = np.full((len(BANDS), g["H"], g["W"]), np.nan, np.float32)
    for b, (key, name) in enumerate(BANDS):
        stack = np.full((len(used), g["H"], g["W"]), np.nan, np.float32)
        for s, it in enumerate(used):
            dn = reproj(it["assets"][key]["href"], g, Resampling.bilinear, np.float32)
            ok = clear[s] & (dn > 0)
            stack[s][ok] = dn[ok] * SCALE + OFFSET
        with warnings.catch_warnings():             # all-NaN cells stay NaN, by design
            warnings.simplefilter("ignore", RuntimeWarning)
            composite[b] = np.nanmedian(stack, axis=0)
        print(f"  {name}: median over clear observations, "
              f"finite on {100 * np.isfinite(composite[b])[g['land']].mean():.1f}% of land")
        del stack

    covered = np.isfinite(composite).all(axis=0)
    land_cov = float(covered[g["land"]].mean())
    prof = dict(driver="GTiff", height=g["H"], width=g["W"], count=len(BANDS), dtype="float32",
                crs=g["crs"], transform=g["transform"], nodata=float("nan"), compress="deflate",
                predictor=3)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(composite)
        dst.descriptions = tuple(name for _, name in BANDS)
        dst.update_tags(SOURCE="landsat-c2-l2 (Microsoft Planetary Computer)",
                        UNITS="surface reflectance", COMPOSITE="median of QA-clear observations",
                        DATES=f"{a.start}/{a.end}", MONTHS=",".join(map(str, a.months)))
    cnt_path = out.with_name(out.stem + "_clear_count.tif")
    with rasterio.open(cnt_path, "w", **dict(prof, count=1, dtype="uint16", nodata=None,
                                             predictor=2)) as dst:
        dst.write(count, 1)
        dst.set_band_description(1, "n_clear_observations")

    meta = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        generator="preprocessing/landsat_composite.py", preprocessing_commit=preprocessing_commit(),
        ref=str(a.ref), bands=[name for _, name in BANDS], scale=SCALE, offset=OFFSET,
        qa_reject_bits="QA_PIXEL bits 0-5; QA_RADSAT != 0", dates=[a.start, a.end],
        months=a.months, max_scene_cloud=a.max_scene_cloud,
        max_scenes_per_tile=a.max_scenes_per_tile,
        scenes=[dict(id=it["id"], datetime=it["properties"]["datetime"],
                     cloud=it["properties"]["eo:cloud_cover"],
                     platform=it["properties"]["platform"]) for it in used],
        failed_scenes=failed, land_coverage=land_cov,
        clear_count_on_land=dict(min=int(count[g["land"]].min()),
                                 median=float(np.median(count[g["land"]])),
                                 max=int(count[g["land"]].max())))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out} ({len(used)} scenes; all 7 bands finite on {100 * land_cov:.1f}% of land; "
          f"clear observations per land cell: median {meta['clear_count_on_land']['median']:.0f}, "
          f"min {meta['clear_count_on_land']['min']})")
    if land_cov < 0.99:
        print(f"WARNING: {100 * (1 - land_cov):.1f}% of land has no clear observation in some band; "
              "widen --start/--end or --months before using this stack.")


if __name__ == "__main__":
    raise SystemExit(main())
