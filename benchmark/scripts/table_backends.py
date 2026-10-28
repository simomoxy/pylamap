#!/usr/bin/env python3
"""
Backend table: seconds per surface of JAX and Numba against the band set.

Warm end-to-end mean (raster load, lookup tables, kernel, write) of
time_bands.py, per band count, at k = 15 and with all sites, with the widest
integer range of the band set, which sets the width of JAX's lookup tables.

Usage:
    python benchmark/scripts/table_backends.py --results PATTERNS/frozen_results/runtime/bands \\
        --output PATTERNS/pyLAMAP_Patterns/tables/backends.tex
"""

import argparse
import os
from pathlib import Path

import pandas as pd

# The frozen results, or the copy PYLAMAP_FROZEN points to.
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", "PATTERNS/frozen_results"))

CAPTION = (r"Seconds per surface of the JAX and Numba backends against the band set, warm and "
           r"end-to-end (raster load, lookup tables, kernel, write), on the study window "
           r"(3.15\,M land cells, 105 Bronze Age sites), mean of three runs. JAX ran on one A100 "
           r"GPU, Numba on 16 cores (Table~\ref{tab:hardware}). The widest integer range sets the "
           r"width of JAX's lookup tables. Bands beyond the five terrain bands are Landsat 8/9 "
           r"surface reflectance $\times$10,000.")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=FROZEN / "runtime/bands")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    t = pd.concat(pd.read_csv(a.results / b / "band_timing.csv") for b in ("jax", "numba"))
    warm = t.pivot_table(index=["n_bands", "max_int_range"], columns=["backend", "k"],
                         values="warm_mean")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{CAPTION}}}", r"\label{tab:backends}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{JAX} & \multicolumn{2}{c}{Numba} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Bands & Widest range & $k=15$ & All sites & $k=15$ & All sites \\", r"\midrule"]
    for (n_bands, width), row in warm.iterrows():
        name = f"{n_bands} (terrain)" if n_bands == 5 else f"{n_bands}"
        cells = [f"{row[(b, k)]:.1f}" for b in ("jax", "numba") for k in (15, 0)]
        lines.append(f"{name} & {width:,} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    a.output.write_text("\n".join(lines) + "\n")
    print(f"-> {a.output}")


if __name__ == "__main__":
    main()
