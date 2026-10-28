"""
pyLAMAP quickstart — generate a synthetic landscape, run LAMAP, score it.

    python examples/quickstart.py

Runs in a few seconds on a laptop CPU and needs no external data. It exists so
you can confirm the install works and see the expected input format end to end.

What it does:

  1. writes a 5-band synthetic raster + a knownsite CSV (see synthetic_data.py)
  2. runs the JAX backend over every cell of the raster
  3. reports how well the resulting surface recovers the latent site potential
     the synthetic sites were drawn from

Step 3 is a sanity check on the *machinery*, not a validation of LAMAP: the
generator and the model share an assumption (sites occupy a compact
environmental niche), so a high score here means the pipeline is wired up
correctly, nothing more. Real validation lives in ``benchmark/``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from synthetic_data import BAND_NAMES, write_example_dataset  # noqa: E402


def rank_auc(scores: np.ndarray, truth: np.ndarray, top_frac: float = 0.05) -> float:
    """AUC-style score: P(a high-potential cell outranks a random cell).

    ``truth`` is the latent potential; its top ``top_frac`` of cells stand in
    for "real" sites. Computed from rank statistics, so no scipy needed.
    """
    k = max(1, int(round(top_frac * truth.size)))
    positive = np.zeros(truth.size, dtype=bool)
    positive[np.argsort(truth.ravel())[-k:]] = True

    order = np.argsort(scores.ravel(), kind="stable")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    n_pos = int(positive.sum())
    n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--outdir", default="example_output", help="Output directory")
    ap.add_argument("--height", type=int, default=80)
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--n-sites", type=int, default=8)
    ap.add_argument("--maxsites", type=int, default=8,
                    help="Nearest known sites contributing to each cell")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    outdir = pathlib.Path(args.outdir)

    # --- 1. Data -----------------------------------------------------------
    raster_path, csv_path, df, potential = write_example_dataset(
        outdir,
        height=args.height,
        width=args.width,
        n_sites=args.n_sites,
        seed=args.seed,
    )
    n_cells = args.height * args.width
    print(f"[1/3] raster {raster_path}  bands={BAND_NAMES}")
    print(f"      sites  {csv_path}  {args.n_sites} sites / {len(df)} site pixels")
    print(f"      {args.n_sites} confirmed sites out of {n_cells:,} cells "
          f"({100 * args.n_sites / n_cells:.3f}% of the map) — the rest are "
          f"unlabelled, not known-empty")

    # --- 2. LAMAP ----------------------------------------------------------
    # Imported here so the data step above still runs if JAX is misconfigured.
    from pylamap import par_lamap_jax

    surface_path = outdir / "lamap_surface.tif"
    print(f"[2/3] running JAX backend over {n_cells:,} cells ...")
    t0 = time.perf_counter()
    surface, _ = par_lamap_jax(
        df=df,
        raster_path=str(raster_path),
        output_path=str(surface_path),
        maxsites=args.maxsites,
        weightfun=None,          # unweighted; try 'exponential' with weightparams
        weightparams=np.array([0.5]),
        interpolate=False,       # floor-based O(1) lookup — matches R
        normalization=None,      # keep integer features — required for R equivalence
        save_surface=True,
    )
    elapsed = time.perf_counter() - t0

    # --- 3. Score ----------------------------------------------------------
    auc = rank_auc(surface, potential)
    supported = float((surface > 0).mean())
    print(f"[3/3] surface {surface_path}  {elapsed:.2f}s "
          f"({n_cells / elapsed:,.0f} cells/s)")
    print(f"      range      : [{surface.min():.4g}, {surface.max():.4g}]")
    print(f"      in support : {100 * supported:.1f}% of cells nonzero")
    print(f"      rank AUC   : {auc:.3f}  (0.5 = chance)")

    if auc < 0.6:
        print("\nWARNING: AUC near chance — the pipeline ran but recovered no "
              "structure. Please open an issue with this output attached.")
        return 1
    print("\nOK. Open lamap_surface.tif in QGIS, or re-run with "
          "--maxsites/--n-sites to see how the surface responds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
