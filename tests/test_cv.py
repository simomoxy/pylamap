"""Fold construction, buffer and scoring rules of pylamap.cv on a synthetic grid."""

import numpy as np
import pytest
from rasterio.transform import from_origin

from pylamap import cv

PIX = 10.0  # metres per pixel
T = from_origin(0.0, 1000.0, PIX, PIX)


def disc_raster(centres_rc, radius_px, shape=(100, 100)):
    """Site id i+1 on every pixel within radius_px of centre i."""
    rr, cc = np.mgrid[:shape[0], :shape[1]]
    ids = np.zeros(shape, np.int32)
    for i, (r, c) in enumerate(centres_rc):
        ids[(rr - r) ** 2 + (cc - c) ** 2 <= radius_px ** 2] = i + 1
    return ids


def test_touching_discs_form_one_cluster():
    ids = disc_raster([(20, 20), (20, 25), (70, 70)], radius_px=3)
    c = cv.site_clusters(ids, T)
    assert c.n == 2
    assert c.site_cluster[1] == c.site_cluster[2] != c.site_cluster[3]


def test_edge_distance_is_centroid_distance_minus_radii():
    ids = disc_raster([(50, 10), (50, 60)], radius_px=3)
    c = cv.site_clusters(ids, T)
    centroid_d = np.linalg.norm(c.centroids[0] - c.centroids[1])
    assert centroid_d == pytest.approx(500.0)
    expected = centroid_d - c.radii[0] - c.radii[1]
    assert cv.edge_distances(c)[0, 1] == pytest.approx(expected)
    assert expected == pytest.approx(500.0 - 2 * 35.0)   # radius 3 px + half pixel


def test_buffer_removes_only_training_clusters_within_distance():
    # Test cluster at column 10; training clusters 15, 30 and 80 px away.
    ids = disc_raster([(50, 10), (50, 25), (50, 40), (50, 90)], radius_px=1)
    c = cv.site_clusters(ids, T)
    order = np.argsort(c.centroids[:, 0])          # left to right
    folds = np.ones(c.n, int)
    folds[order[0]] = 0
    edge = cv.edge_distances(c)
    # Edge distances from the test cluster: 150-30, 300-30, 800-30 m.
    train, buffered, test = cv.split(folds, 0, edge, buffer_m=200.0)
    assert set(test) == {order[0]}
    assert set(buffered) == {order[1]}
    assert set(train) == {order[2], order[3]}
    train0, buffered0, _ = cv.split(folds, 0, edge, buffer_m=0.0)
    assert len(buffered0) == 0 and len(train0) == 3


def test_fold_sizes_are_balanced():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(0, 1, (40, 2)), rng.normal(10, 1, (7, 2))])
    for folds in (cv.uniform_folds(len(pts), 5, 0), cv.spatial_folds(pts, 5, 0)):
        sizes = np.bincount(folds, minlength=5)
        assert sizes.max() - sizes.min() <= 1


def test_partition_key_ignores_fold_numbering():
    a = np.array([0, 0, 1, 1, 2])
    b = np.array([2, 2, 0, 0, 1])
    assert cv.partition_key(a) == cv.partition_key(b)
    assert cv.partition_key(a) != cv.partition_key(np.array([0, 1, 1, 0, 2]))


def test_score_population_excludes_discs_and_off_land_cells():
    ids = disc_raster([(20, 20), (70, 70)], radius_px=2)
    c = cv.site_clusters(ids, T)
    centres = np.zeros_like(ids)
    centres[20, 20] = centres[70, 70] = 1
    surface = np.zeros(ids.shape)
    surface[:, :10] = np.nan                      # off land
    test = [c.site_cluster[1]]
    s = cv.score_pu(surface, centres, c, test)
    n_disc = int((ids > 0).sum())
    assert s["n_pos"] == 1
    assert s["n_neg"] == ids.size - 100 * 10 - n_disc


def test_fold_regions_follow_nearest_cluster_and_skip_off_land():
    ids = disc_raster([(50, 10), (50, 90)], radius_px=2)
    c = cv.site_clusters(ids, T)
    folds = np.empty(c.n, np.int64)
    folds[c.site_cluster[1]], folds[c.site_cluster[2]] = 0, 1
    land = np.ones(ids.shape, bool)
    land[:, 45:55] = False
    regions = cv.fold_regions(folds, c, T, land)
    assert (regions[:, :45] == 0).all()
    assert (regions[:, 55:] == 1).all()
    assert (regions[:, 45:55] == -1).all()


def test_regional_score_keeps_only_the_test_region_as_negatives():
    ids = disc_raster([(50, 10), (50, 90)], radius_px=2)
    c = cv.site_clusters(ids, T)
    centres = np.zeros_like(ids)
    centres[50, 10] = centres[50, 90] = 1
    folds = np.empty(c.n, np.int64)
    folds[c.site_cluster[1]], folds[c.site_cluster[2]] = 0, 1
    regions = cv.fold_regions(folds, c, T, np.ones(ids.shape, bool))
    # The test site scores above the other region but at the level of its own.
    surface = np.where(regions == 0, 0.5, 0.0)
    test = [c.site_cluster[1]]
    glob = cv.score_pu(surface, centres, c, test)
    reg = cv.score_pu(surface, centres, c, test, region=regions == 0)
    assert glob["auc"] > reg["auc"]
    assert reg["auc"] == pytest.approx(0.5)
    assert reg["n_neg"] == int(((regions == 0) & (c.labels < 0)).sum())
