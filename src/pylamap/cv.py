"""
Cross-validation folds and presence-only scoring for LAMAP surfaces.

UNIT OF HOLD-OUT: THE SITE CLUSTER
----------------------------------
Sites whose label discs touch form one connected component (a cluster). A fold
holds out whole clusters: holding out one site of a touching pair would leave
its neighbour's disc, i.e. part of the same footprint, in training.

TWO FOLD TYPES
--------------
uniform_folds   clusters assigned to folds at random, sizes as equal as possible.
spatial_folds   clusters grouped by K-means on their centroids, each assigned
                to a centre so that fold sizes differ by at most one; test
                folds are contiguous regions of equal size.

BUFFER, IN METRES, PER TEST FOLD
--------------------------------
For a test fold, every training cluster whose footprint lies within B metres of
any test cluster's footprint is removed from that fold's training set. Distance
is edge to edge: centroid distance minus both footprint radii. The rule needs
no raster, so the raster edge cannot act as a boundary, and a removed cluster
leaves training for that fold only.

SCORING POPULATION
------------------
Positives are the centre pixels of the test fold's sites. Negatives are land
cells (finite surface) outside every site disc. Disc pixels of training,
buffered and test clusters are scored as neither, so uniform and spatial folds
are scored on the same population and differ only in which sites are held out.

REGIONAL NEGATIVES, SPATIAL FOLDS
---------------------------------
Drawn from the whole landscape, the negatives of a spatial fold lie mostly in
other folds' regions, so a surface scores well whenever the test region as a
whole differs from the rest of the landscape, without ranking sites above
their own surroundings. fold_regions assigns every land cell to the fold of
its nearest site cluster, and score_pu with that region keeps only the test
fold's own cells as negatives: the question an extrapolation into an
unsurveyed area poses.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score


@dataclass
class Clusters:
    """Connected components of the site-disc raster."""
    labels: np.ndarray        # (H, W) int, cluster id per disc pixel, -1 elsewhere
    site_cluster: dict        # site id -> cluster id
    centroids: np.ndarray     # (n, 2) cluster centroids in map units (x, y)
    radii: np.ndarray         # (n,) max centroid-to-pixel distance + half a pixel

    @property
    def n(self):
        return len(self.centroids)


def site_clusters(disc_ids: np.ndarray, transform) -> Clusters:
    """Group sites into clusters of touching discs.

    disc_ids is a label raster carrying the site id on every disc pixel and 0
    elsewhere; transform is its affine (rasterio) transform.
    """
    comp, n = ndimage.label(disc_ids > 0, structure=np.ones((3, 3)))
    labels = comp.astype(np.int64) - 1
    rows, cols = np.nonzero(comp)
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    cid = labels[rows, cols]

    counts = np.bincount(cid, minlength=n)
    cx = np.bincount(cid, xs, minlength=n) / counts
    cy = np.bincount(cid, ys, minlength=n) / counts
    d = np.hypot(xs - cx[cid], ys - cy[cid])
    radii = np.zeros(n)
    np.maximum.at(radii, cid, d)
    radii += 0.5 * max(abs(transform.a), abs(transform.e))

    ids = disc_ids[rows, cols]
    site_cluster = {int(s): int(c) for s, c in zip(ids, cid)}
    return Clusters(labels, site_cluster, np.column_stack([cx, cy]), radii)


def uniform_folds(n_clusters: int, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per cluster, random, fold sizes differing by at most one."""
    rng = np.random.default_rng(seed)
    folds = np.arange(n_clusters) % n_folds
    return rng.permutation(folds)


def spatial_folds(centroids: np.ndarray, n_folds: int = 5, seed: int = 0,
                  n_iter: int = 50) -> np.ndarray:
    """Fold id per cluster: contiguous K-means regions under a size cap.

    Centres start at n_folds clusters drawn at random; each cluster then goes
    to a centre by a minimum-total-distance assignment in which every centre
    receives floor(n / n_folds) or ceil(n / n_folds) clusters, and centres move to their members' mean,
    until the folds stop changing. Random starts reach different local optima,
    so seeds give different partitions; some coincide, which partition_key
    detects.
    """
    n = len(centroids)
    cap = int(np.ceil(n / n_folds))
    # The first floor(n / n_folds) slots of every centre are made cheaper by
    # more than any distance, so they all fill and fold sizes differ by <= 1.
    floor = n // n_folds
    mandatory = np.tile(np.arange(cap) < floor, n_folds)
    rng = np.random.default_rng(seed)
    centres = centroids[rng.choice(n, n_folds, replace=False)]
    folds = None
    for _ in range(n_iter):
        d = np.linalg.norm(centroids[:, None] - centres[None], axis=2)
        slots = np.repeat(d, cap, axis=1)               # (n, n_folds * cap)
        slots[:, mandatory] -= 2 * d.max() + 1
        _, col = linear_sum_assignment(slots)
        new = col // cap
        if folds is not None and np.array_equal(new, folds):
            break
        folds = new
        centres = np.array([centroids[folds == f].mean(0) for f in range(n_folds)])
    return folds


def partition_key(folds: np.ndarray) -> tuple:
    """Identical for two fold vectors that group the clusters the same way."""
    groups = [tuple(np.flatnonzero(folds == f)) for f in np.unique(folds)]
    return tuple(sorted(groups))


def edge_distances(clusters: Clusters) -> np.ndarray:
    """Footprint-to-footprint distance between every pair of clusters."""
    c, r = clusters.centroids, clusters.radii
    d = np.linalg.norm(c[:, None] - c[None], axis=2) - r[:, None] - r[None]
    return np.maximum(d, 0.0)


def split(folds: np.ndarray, test_fold: int, edge_dist: np.ndarray,
          buffer_m: float = 0.0):
    """Train, buffered and test cluster ids for one test fold."""
    test = np.flatnonzero(folds == test_fold)
    rest = np.flatnonzero(folds != test_fold)
    if buffer_m > 0 and len(test):
        near = edge_dist[np.ix_(rest, test)].min(axis=1) < buffer_m
    else:
        near = np.zeros(len(rest), bool)
    return rest[~near], rest[near], test


def fold_regions(folds: np.ndarray, clusters: Clusters, transform,
                 land: np.ndarray) -> np.ndarray:
    """Fold id per land cell, the fold of its nearest cluster centroid; -1 off land.

    Nearest cluster rather than nearest K-means centre: the size cap in
    spatial_folds assigns some clusters to a centre other than their nearest,
    and a region built from centres would then leave those test sites outside
    their own fold's region.
    """
    rows, cols = np.nonzero(land)
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    _, nearest = cKDTree(clusters.centroids).query(np.column_stack([xs, ys]))
    regions = np.full(land.shape, -1, np.int64)
    regions[rows, cols] = np.asarray(folds)[nearest]
    return regions


def score_pu(surface: np.ndarray, centres: np.ndarray, clusters: Clusters,
             test_clusters, region: np.ndarray | None = None) -> dict:
    """Presence-only ROC-AUC of one fold's surface.

    centres is a raster carrying a site id (or any positive value) on each
    site's centre pixel. Positives: centre pixels inside test clusters.
    Negatives: finite-surface cells outside every disc, and inside region
    (boolean raster) when one is given.
    """
    land = np.isfinite(surface)
    in_test = np.isin(clusters.labels, np.asarray(test_clusters))
    pos = land & (centres > 0) & in_test
    neg = land & (clusters.labels < 0)
    if region is not None:
        neg &= region
    y = np.concatenate([np.ones(pos.sum(), bool), np.zeros(neg.sum(), bool)])
    s = np.concatenate([surface[pos], surface[neg]])
    auc = float(roc_auc_score(y, s)) if pos.any() and neg.any() else float("nan")
    return dict(auc=auc, n_pos=int(pos.sum()), n_neg=int(neg.sum()))
