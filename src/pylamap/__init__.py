"""
pylamap: LAMAP, the Locally-Adaptive Model of Archaeological Potential, with JAX and Numba backends.

Two backends compute the same surface:

* ``par_lamap_jax``   — the accelerated backend (JAX; CPU, CUDA or Metal).
* ``par_lamap_numba`` — the reference backend, kept for equivalence testing.
  Numba is an optional dependency: ``pip install 'pylamap[numba]'``.
"""

__version__ = "1.0.0"

from pylamap.dataset import LAMAPDataLoader
from pylamap.metrics import compute_metrics
from pylamap.surface_features import SegmentationFeatureEncoder

# Both backends are resolved lazily (PEP 562), so neither optional dependency is
# imported unless used, and a missing one raises a precise ImportError instead
# of failing deep inside the call. The symmetry matters on clusters, where the
# two need mutually exclusive module sets (a CUDA-enabled jax cannot be loaded
# alongside a numba built for another toolchain): ``import pylamap`` must
# succeed with either one alone.
_LAZY_BACKENDS = {
    "par_lamap_jax":   ("pylamap.lamap_jax", "the JAX backend", "pylamap[cuda]"),
    "par_lamap_numba": ("pylamap.parlamap",  "the optional Numba reference backend",
                        "pylamap[numba]"),
}


def __getattr__(name):
    if name in _LAZY_BACKENDS:
        module_name, description, extra = _LAZY_BACKENDS[name]
        try:
            module = __import__(module_name, fromlist=[name])
            attr = getattr(module, name)
        except ImportError as exc:
            raise ImportError(
                f"pylamap.{name} requires {description}. "
                f"Install it with:  pip install '{extra}'"
            ) from exc
        globals()[name] = attr  # resolve once
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "LAMAPDataLoader",
    "SegmentationFeatureEncoder",
    "compute_metrics",
    "par_lamap_jax",
    "par_lamap_numba",
]
