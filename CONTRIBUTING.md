# Contributing to pyLAMAP

Thanks for considering a contribution. This is a small research package, so the
process is lightweight — please still read this before opening a PR.

## Reporting a bug

Open a [GitHub issue](https://github.com/simomoxy/pylamap/issues). Include:

- your OS, Python version, and `pip show pylamap jax` output
- whether you're on the JAX-only install or `pylamap[numba]`
- a minimal reproduction — `examples/quickstart.py` plus the smallest diff that
  triggers the problem is ideal
- the full traceback

## Requesting a feature / asking a question

Open an issue and describe the use case, not just the API you'd like. LAMAP's
input contract (raster bands + a knownsite table, see `examples/README.md`) is
intentionally narrow; if your use case needs something outside it, say what
you're trying to predict and from what data.

## Development setup

```bash
git clone https://github.com/simomoxy/pylamap.git
cd pylamap
pip install -e '.[test,numba]'   # numba is optional but needed for equivalence tests
pytest -v
```

`pytest -v` alone (without `numba`) runs the JAX-only subset and skips the
Numba/equivalence tests — see `tests/test_backends.py`'s module docstring for
the exact split.

## Before opening a PR

- `pytest -v` passes locally with both install shapes if you touched anything
  shared between backends (`.[test]` and `.[test,numba]`)
- new behavior has a test in `tests/test_backends.py`
- if you changed `par_lamap_jax` or `par_lamap_numba`'s numerics, run
  `examples/quickstart.py` and confirm the AUC print at the end is still
  sane (>0.6) — it's a cheap end-to-end sanity check
- if you touched anything the paper's equivalence claims depend on (the
  inclusion-exclusion combination step, the Hyman spline, `densdf_new`,
  integer-step handling), say so explicitly in the PR description — those
  changes need a benchmark re-run, not just unit tests (see `benchmark/README.md`)

## Code style

Match the surrounding file: this codebase favors explicit shapes and dtypes in
docstrings (especially in `lamap_jax.py`, where JAX needs static shapes) and
comments that explain *why*, not *what*. No enforced formatter/linter yet —
keep diffs narrowly scoped and consistent with nearby code.

## Scope note

The two backends (`lamap_jax.py`, the accelerated path; `parlamap.py`/`lamap.py`,
the Numba reference path kept for equivalence testing) are expected to agree
to floating-point tolerance. If a change makes one diverge from the other
without an explicit reason, that's a bug, not a feature — see the "Key design
invariants" section of `README.md`.

## License

By contributing, you agree your contribution is licensed under the project's
GPL-3.0-or-later license (see `LICENSE`).
