#!/usr/bin/env python
"""Peak memory of one LAMAP surface vs raster size, band count and k.

Each configuration runs in its own child process, so its peak is not hidden
by an earlier, larger one. Recorded per configuration:

    call_peak_mb      high-water resident set during the LAMAP call alone,
                      the figure to report. On Linux the kernel's VmHWM is
                      reset through /proc/self/clear_refs just before the call
                      and read back after it (exact); elsewhere the resident
                      set is sampled every 5 ms (a lower bound), recorded in
                      peak_method
    peak_rss_mb       the child's lifetime high-water resident set (os.wait4
                      ru_maxrss). For Numba this is the JIT compiler's peak
                      (1.2-1.6 GB) at every size below the full 12-band grid,
                      so it bounds the job, not the surface
    warmup_peak_mb    Numba only: high-water mark after a warm-up surface on a
                      64x64 window, which compiles the kernels first
    baseline_rss_mb   resident set just before the LAMAP call (imports, site
                      table loaded, kernels compiled), so call_peak -
                      baseline is what the call adds
    lut_mb            JAX only: the integer lookup tables actually built,
                      IntegerLUTs.{luts, coeffs, mins, lens}. luts and coeffs
                      are (sites, bands, widest integer range) x 4 B and x16 B,
                      so the band with the widest range pads every other band
    device_peak_mb    JAX on GPU only: peak_bytes_in_use on the device. The
                      kernel runs in chunks of PYLAMAP_JAX_CHUNK cells
                      (library default 200,000, recorded as jax_chunk), which
                      bounds the (cells x sites) distance tensor; JAX compiles
                      per shape, so its host peak includes compilation
    seconds           wall time of the call, end to end

INPUTS
    Terrain (5 bands of the LAMAP-ready stack) followed by the Landsat
    surface-reflectance composite (7 bands, x10000 to integers), NaN off land,
    written once to <output>/inputs/. --bands N takes the first N of these 12,
    so N <= 5 is terrain only and N > 5 adds reflectance bands, whose integer
    range (thousands of levels) is what widens the LUTs. Sites are every disc
    pixel of the period's labels, read once from the full stack. Cyprus
    defaults to the Bronze Age sites of the k-sweep and the R benchmark
    (105 sites, 33,059 samples), so memory and runtime describe one dataset;
    the terrain stack is pixel-identical to the k-sweep's 5-band raster.

    --sizes crops a window centred on the grid; sites outside it are kept with
    their true distances (the window is a tile of the full study area), so
    k = all means every site at every size.

    python benchmark/scripts/profile_memory.py --backend numba \
        --sizes 500x500 1000x1000 full --bands 1 3 5 8 12 --k-values 15 0
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Labels outside run_cv's {period} pattern: the Bronze Age discs are stored
# with the bottom_left terrain they were drawn on.
DISCS = {("cyprus", "bronze_age"):
         "cyprus/labels/nasadem_bottom_left/bronze_age_labels_radius=295_with_ids.tif"}
sys.path.insert(0, str(HERE))

FIELDS = ["dataset", "period", "backend", "height", "width", "land_cells",
          "n_bands", "bands", "k", "n_sites", "n_samples", "max_int_range",
          "warmup_peak_mb", "baseline_rss_mb", "call_peak_mb", "peak_method",
          "peak_rss_mb", "lut_mb",
          "device_peak_mb", "jax_chunk", "seconds", "status"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=["numba", "jax"])
    p.add_argument("--dataset", default="cyprus", choices=["cyprus", "sagalassos"])
    p.add_argument("--period", default="bronze_age")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--sizes", nargs="+", default=["500x500", "1000x1000", "full"],
                   help="HxW windows centred on the grid, or 'full'")
    p.add_argument("--bands", nargs="+", type=int, default=[1, 3, 5, 8, 12])
    p.add_argument("--k-values", nargs="+", type=int, default=[15, 0],
                   help="0 = all sites")
    p.add_argument("--workers", type=int, default=16, help="Numba threads")
    p.add_argument("--output", type=Path, default=Path("results/benchmark/memory"))
    p.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    return p.parse_args()


def rss_mb():
    """Current resident set; /proc on Linux, psutil elsewhere."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:
        import psutil
        return psutil.Process().memory_info().rss / 2**20


class CallPeak:
    """High-water resident set over a with-block.

    Linux >= 4.0: writing 5 to /proc/self/clear_refs resets VmHWM to the
    current resident set, so VmHWM after the block is its exact peak.
    Elsewhere a thread samples the resident set every 5 ms, which misses
    allocations shorter than that.
    """

    def __enter__(self):
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            self.method = "vmhwm"
        except OSError:
            import threading
            self.method, self._max = "sampled", rss_mb()
            self._stop = threading.Event()

            def sample():
                while not self._stop.wait(0.005):
                    self._max = max(self._max, rss_mb())
            self._thread = threading.Thread(target=sample, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.method == "vmhwm":
            with open("/proc/self/status") as f:
                kb = next(int(l.split()[1]) for l in f if l.startswith("VmHWM:"))
            self.mb = kb / 2**10
        else:
            self._stop.set()
            self._thread.join()
            self.mb = max(self._max, rss_mb())
        return False


def maxrss_mb(ru_maxrss):
    # Linux reports kilobytes, macOS bytes.
    return ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


# --------------------------------------------------------------------------
# Parent: inputs once, then one child per configuration
# --------------------------------------------------------------------------

def prepare(a):
    """Write the 12-band stack and the full site table; return paths.

    The site table is CSV, not a pickle: the Numba (foss-2025a, numpy 2) and
    JAX (2024a, numpy 1.26) stacks share these inputs, and numpy 2 pickles do
    not load under numpy 1.
    """
    import rasterio
    from run_cv import DATA, DATASETS, TERRAIN_BANDS, site_table

    data_dir = a.data_dir or DATA
    spec = DATASETS[a.dataset]
    inputs = a.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    stack_path = inputs / f"{a.dataset}_terrain_landsat12.tif"
    sites_path = inputs / f"{a.dataset}_{a.period}_sites.csv"
    discs = data_dir / DISCS.get((a.dataset, a.period),
                                 spec["discs"].format(period=a.period))
    if stack_path.exists() and sites_path.exists():
        return stack_path, sites_path
    if stack_path.exists():
        df = site_table(stack_path, discs)
        df.to_csv(sites_path, index=False)
        return stack_path, sites_path

    with rasterio.open(data_dir / spec["dem"].format(period=a.period)) as src:
        dem = src.read(list(range(1, TERRAIN_BANDS + 1))).astype(np.float32)
        names = list(src.descriptions[:TERRAIN_BANDS])
        profile = src.profile
    with rasterio.open(data_dir / spec["landsat"]) as src:
        bands = list(spec["landsat_bands"])
        ls = np.round(src.read(bands).astype(np.float32) * spec["landsat_scale"])
        names += [src.descriptions[b - 1] or f"landsat_b{b}" for b in bands]
    stack = np.concatenate([dem, ls])
    land = np.isfinite(stack).all(axis=0)
    stack[:, ~land] = np.nan

    profile = {k: v for k, v in profile.items()
               if k not in ("blockxsize", "blockysize", "tiled")}
    profile.update(count=stack.shape[0], dtype="float32", nodata=np.nan,
                   compress="deflate")
    with rasterio.open(stack_path, "w", **profile) as dst:
        dst.write(stack)
        dst.descriptions = tuple(names)

    df = site_table(stack_path, discs)
    df.to_csv(sites_path, index=False)
    print(f"Inputs: {stack.shape[0]} bands, {land.sum():,} land cells, "
          f"{df['id'].nunique()} sites, {len(df):,} samples")
    return stack_path, sites_path


def write_window(stack_path, size, n_bands, out_dir):
    """Crop the centred window and keep the first n_bands; return path, origin."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(stack_path) as src:
        if size == "full":
            h, w = src.height, src.width
        else:
            h, w = (min(int(v), lim) for v, lim in
                    zip(size.lower().split("x"), (src.height, src.width)))
        row0, col0 = (src.height - h) // 2, (src.width - w) // 2
        win = Window(col0, row0, w, h)
        data = src.read(list(range(1, n_bands + 1)), window=win)
        profile = src.profile.copy()
        profile.update(height=h, width=w, count=n_bands,
                       transform=src.window_transform(win))
        names = src.descriptions[:n_bands]
    path = out_dir / f"window_{h}x{w}_b{n_bands}.tif"
    if not path.exists():
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data)
            dst.descriptions = names
    land = int(np.isfinite(data).all(axis=0).sum())
    return path, row0, col0, h, w, land


def run_child(cfg_path):
    """Run one configuration in a fresh interpreter; return (result, peak MB)."""
    proc = subprocess.Popen([sys.executable, __file__, "--child", str(cfg_path)])
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.returncode, maxrss_mb(usage.ru_maxrss)


def main_parent(a):
    stack_path, sites_path = prepare(a)
    out_dir = a.output / f"{a.dataset}_{a.period}_{a.backend}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "memory_results.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != FIELDS:
                sys.exit(f"{csv_path} has other columns than this script "
                         "writes; move it aside to start a new profile")
            done = {(r["height"], r["width"], r["n_bands"], r["k"])
                    for r in rd if r["status"] == "ok"}

    for size in a.sizes:
        for nb in a.bands:
            win_path, row0, col0, h, w, land = write_window(
                stack_path, size, nb, a.output / "inputs")
            warm_path, wrow0, wcol0, *_ = write_window(
                stack_path, "64x64", nb, a.output / "inputs")
            for k in a.k_values:
                if (str(h), str(w), str(nb), str(k)) in done:
                    continue
                tag = f"{h}x{w}_b{nb}_k{k}"
                cfg = dict(backend=a.backend, raster=str(win_path),
                           sites=str(sites_path), n_bands=nb, k=k,
                           row0=row0, col0=col0, workers=a.workers,
                           warmup=str(warm_path), warm_row0=wrow0,
                           warm_col0=wcol0,
                           result=str(out_dir / f"{tag}.json"))
                cfg_path = out_dir / f"{tag}_cfg.json"
                cfg_path.write_text(json.dumps(cfg))
                print(f"[{a.backend}] {tag}: {land:,} land cells ...", flush=True)
                rc, peak = run_child(cfg_path)
                res = (json.loads(Path(cfg["result"]).read_text())
                       if rc == 0 and Path(cfg["result"]).exists() else {})
                row = dict(dataset=a.dataset, period=a.period, backend=a.backend,
                           height=h, width=w, land_cells=land, n_bands=nb, k=k,
                           peak_rss_mb=round(peak, 1),
                           status="ok" if rc == 0 else f"exit {rc}", **res)
                print(f"    call peak {res.get('call_peak_mb', float('nan')):,.0f} MB, "
                      f"process peak {peak:,.0f} MB, baseline "
                      f"{res.get('baseline_rss_mb', float('nan')):,.0f} MB, "
                      f"LUT {res.get('lut_mb', '')} MB, "
                      f"{res.get('seconds', float('nan')):.1f} s  [{row['status']}]",
                      flush=True)
                new = not csv_path.exists()
                with open(csv_path, "a", newline="") as f:
                    wr = csv.DictWriter(f, FIELDS, extrasaction="ignore")
                    if new:
                        wr.writeheader()
                    wr.writerow(row)


# --------------------------------------------------------------------------
# Child: one LAMAP surface
# --------------------------------------------------------------------------

def main_child(cfg_path):
    import pandas as pd
    from pylamap.utils_common import feature_columns

    cfg = json.loads(Path(cfg_path).read_text())
    df = pd.read_csv(cfg["sites"], dtype=np.float64, float_precision="round_trip")
    feats = feature_columns(df)
    keep = feats[:cfg["n_bands"]]
    df = df[[c for c in df.columns if c not in feats] + keep].copy()
    # The window is a tile: cells and sites share its origin, sites outside
    # it keep their true distances.
    maxsites = cfg["k"] or None
    res = dict(bands=";".join(keep), n_sites=int(df["id"].nunique()),
               n_samples=len(df))

    def tile(row0, col0):
        out = df.copy()
        out["px"] -= col0
        out["py"] -= row0
        return out

    if cfg["backend"] == "numba":
        import resource
        from pylamap.parlamap import par_lamap_numba

        def surface(raster, sites):
            par_lamap_numba(df=sites, raster_path=raster, output_path="",
                            maxsites=maxsites, weightfun=None, nosupport=0.0,
                            steps_method="std", normalization=None,
                            mask_nodata=True, num_workers=cfg["workers"],
                            save_surface=False)

        surface(cfg["warmup"], tile(cfg["warm_row0"], cfg["warm_col0"]))
        res["warmup_peak_mb"] = round(
            maxrss_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 1)
        sites = tile(cfg["row0"], cfg["col0"])
        res["baseline_rss_mb"] = round(rss_mb(), 1)
        t0 = time.perf_counter()
        with CallPeak() as peak:
            surface(cfg["raster"], sites)
        res["seconds"] = round(time.perf_counter() - t0, 3)
    else:
        import jax
        from pylamap.lamap_jax import build_lamap_context, par_lamap_jax
        df = tile(cfg["row0"], cfg["col0"])
        res["baseline_rss_mb"] = round(rss_mb(), 1)
        t0 = time.perf_counter()
        with CallPeak() as peak:
            ctx = build_lamap_context(df, cfg["raster"], steps_methods=("std",))
            par_lamap_jax(df=df, raster_path=cfg["raster"], output_path="",
                          maxsites=maxsites, weightfun=None, nosupport=0.0,
                          steps_method="std", normalization=None,
                          save_surface=False, context=ctx)
        res["seconds"] = round(time.perf_counter() - t0, 3)
        luts = ctx.luts
        res["lut_mb"] = round(sum(np.asarray(x).nbytes for x in
                                  (luts.luts, luts.coeffs, luts.mins, luts.lens))
                              / 2**20, 2)
        res["max_int_range"] = int(luts.luts.shape[2])
        res["jax_chunk"] = int(os.environ.get("PYLAMAP_JAX_CHUNK", "200000"))
        dev = jax.devices()[0]
        stats = dev.memory_stats() if dev.platform == "gpu" else None
        if stats and "peak_bytes_in_use" in stats:
            res["device_peak_mb"] = round(stats["peak_bytes_in_use"] / 2**20, 1)

    res["call_peak_mb"] = round(peak.mb, 1)
    res["peak_method"] = peak.method
    Path(cfg["result"]).write_text(json.dumps(res))


if __name__ == "__main__":
    args = parse_args()
    if args.child:
        main_child(args.child)
    elif args.backend is None:
        sys.exit("profile_memory.py: --backend is required")
    else:
        main_parent(args)
