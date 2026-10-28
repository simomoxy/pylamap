# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The paper: every table, figure and quoted number
#
# The paper's numbers are computed from a frozen set of result files, which the Zenodo deposit holds
# (`PATTERNS/frozen_results/`, see its README). This notebook rebuilds the paper from them:
#
# 1. Check the files against their checksums.
# 2. Regenerate the tables.
# 3. Regenerate the figures.
# 4. Recompute every number the text quotes and compare it with the paper.
#
# It runs the same scripts as the paper build (`benchmark/scripts/build_paper_assets.sh`) and
# writes into `results/notebooks/paper/`, leaving the manuscript untouched.
#
# The Sagalassos site locations are protected, so the deposit holds no Sagalassos result. The
# tables below therefore show Cyprus only, and the Sagalassos numbers of the text are reported as
# withheld. The Cyprus p-values are adjusted over all tests of the paper, Sagalassos included, and
# the deposit carries those adjusted values. It takes about two
# minutes and needs no GPU and no input data beyond the frozen set, apart from the Cyprus inputs for
# a few counts in the number checks.

# %%
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent
FROZEN = Path(os.environ.get("PYLAMAP_FROZEN", ROOT / "PATTERNS" / "frozen_results")).resolve()
SCRIPTS = ROOT / "benchmark" / "scripts"
OUT = ROOT / "results" / "notebooks" / "paper"
for sub in ("tables", "figures"):
    shutil.rmtree(OUT / sub, ignore_errors=True)
    (OUT / sub).mkdir(parents=True)

if not (FROZEN / "MANIFEST.sha256").exists():
    raise FileNotFoundError("Download the frozen results from Zenodo into PATTERNS/frozen_results.")


def run(script, *args):
    """Run one of the paper's scripts from the repository root and return its output."""
    # A fixed creation date keeps the figure PDFs identical from run to run.
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1767225600", "PYLAMAP_FROZEN": str(FROZEN)}
    done = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, env=env)
    # The number checks exit with 1 when a number does not reproduce; that is reported below.
    if done.returncode not in (0, 1):
        raise RuntimeError(done.stderr[-2000:])
    return done


# %% [markdown]
# ## 1. The files
#
# `MANIFEST.sha256` holds the SHA-256 checksum of every file. A file that differs from the one the
# paper was computed from shows up here.

# %%
lines = (FROZEN / "MANIFEST.sha256").read_text().splitlines()
bad = []
for line in lines:
    digest, rel = line.split("  ", 1)
    if hashlib.sha256((FROZEN / rel).read_bytes()).hexdigest() != digest:
        bad.append(rel)
print(f"{len(lines)} files, {len(bad)} differ from the manifest" + (f": {bad[:5]}" if bad else ""))

# %% [markdown]
# ## 2. Tables
#
# Each table is written as LaTeX, exactly as the manuscript includes it. Below, each is shown as a
# data frame.

# %%
CV = ["--results", FROZEN / "cross_validation"]
TABLES = {
    "cv_main": ("table_main.py", [*CV, "--output", OUT / "tables/cv_main.tex"]),
    "cv_grid": ("table_cv_grid.py", [*CV, "--output", OUT / "tables/cv_grid.tex"]),
    "cv_grid_exp": ("table_cv_grid.py", [*CV, "--weightfun", "exponential",
                                         "--output", OUT / "tables/cv_grid_exp.tex"]),
    "baselines": ("table_baselines.py", ["--baselines", FROZEN / "reference_models",
                                         "--output", OUT / "tables"]),
    "bands": ("table_bands.py", ["--results", FROZEN / "landsat_bands",
                                 "--output", OUT / "tables/bands.tex"]),
    "backends": ("table_backends.py", ["--results", FROZEN / "runtime/bands",
                                       "--output", OUT / "tables/backends.tex"]),
}
for script, args in TABLES.values():
    run(script, *args)


TITLES = {
    "cv_main": "Table 1: k = 20 against all sites",
    "baselines": "Table 3: LAMAP against MaxEnt and logistic regression (* Holm p < 0.05)",
    "cv_grid": "Cross-validation grid, unweighted",
    "bands": "Landsat band comparison",
    "cv_grid_exp": "Cross-validation grid, exponential weighting",
    "gain": "Kvamme's gain at the top 10 % and 20 %",
    "backends": "Backend runtime against the band set (s)",
}


def latex_table(path):
    """The tabular body of a generated table as a data frame."""
    body = path.read_text().split("\\toprule", 1)[1].split("\\bottomrule", 1)[0]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line.endswith("\\\\"):
            continue
        cells = []
        for cell in line[:-2].split("&"):
            cell = re.sub(r"\\multicolumn\{\d+\}\{.\}\{(.*?)\}", r"\1", cell)
            cell = cell.replace("$^{*}$", "*")
            cells.append(re.sub(r"[$\\{}]", "", cell).strip())
        rows.append(cells)
    # The last row before the data is the column header; a grouping row may precede it.
    start = next(i for i, r in enumerate(rows) if r[0] in ("Input", "Landscape", "Bands"))
    return pd.DataFrame(rows[start + 1:], columns=rows[start])


for name, title in TITLES.items():
    print(title)
    display(latex_table(OUT / "tables" / f"{name}.tex"))

# %% [markdown]
# ## 3. Figures
#
# The figure scripts write PDFs, as the manuscript includes them. Matplotlib renders a PNG copy of
# each for display here.

# %%
FIGURES = {
    "plot_cv.py": ["--results", FROZEN / "cross_validation"],
    "plot_ksweep.py": ["--sweep", FROZEN / "runtime/k_sweep", "--memory", FROZEN / "memory"],
    "plot_equivalence.py": ["--results", FROZEN / "equivalence"],
    "plot_island.py": ["--island", FROZEN / "surfaces/cyprus_island_k15.tif"],
    "plot_memory.py": ["--results", FROZEN / "memory"],
}
for script, args in FIGURES.items():
    run(script, *args, "--out", OUT / "figures")
figures = sorted((OUT / "figures").glob("*.pdf"))
print(f"{len(figures)} figures in {OUT.relative_to(ROOT) / 'figures'}: "
      + ", ".join(f.stem for f in figures))

# %%
for pdf in figures:
    png = pdf.with_suffix(".png")
    try:
        subprocess.run(["pdftoppm", "-png", "-r", "80", "-singlefile", str(pdf),
                        str(png.with_suffix(""))], check=True, capture_output=True)
        print(pdf.stem)
        display(Image(filename=str(png)))
    except (FileNotFoundError, subprocess.CalledProcessError):
        print(f"{pdf.stem}: install poppler (pdftoppm) to display the PDFs here")
        break

# %% [markdown]
# ## 4. Every quoted number
#
# Two scripts recompute each number the text quotes, from the frozen results, and compare it with
# the value the paper prints: one for equivalence, runtime and memory, one for cross-validation,
# the reference models and Kvamme's gain.

# %%
checks = []
for script in ["check_numbers_performance.py", "check_numbers_cv.py"]:
    done = run(script)
    # Both checks end on a summary line; without it the script failed before checking.
    if not re.search(r"^\d+ OK", done.stdout, re.M):
        raise RuntimeError(f"{script} did not finish:\n{done.stderr[-2000:]}")
    rows = [line for line in done.stdout.splitlines() if line.count(" | ") == 4]
    frame = pd.read_csv(io.StringIO("\n".join(rows)), sep=r"\s*\|\s*", engine="python",
                        names=["section", "quoted", "paper", "recomputed", "status"])
    checks.append(frame.assign(script=script))
checks = pd.concat(checks, ignore_index=True)
display(checks.groupby(["script", "status"]).size().unstack(fill_value=0))

# %%
withheld = checks[checks["status"] == "WITHHELD"]
mismatch = checks[~checks["status"].isin(["OK", "WITHHELD"])]
print(f"{len(checks)} quoted numbers: {(checks['status'] == 'OK').sum()} reproduced, "
      f"{len(withheld)} withheld (Sagalassos), {len(mismatch)} not reproduced")
display(mismatch if len(mismatch) else checks[checks["status"] == "OK"].sample(10, random_state=0))
