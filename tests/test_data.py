"""Iris loading, Q3 input scaling and the Q4 stratified split."""

import numpy as np

from kiris import data


def test_dataset_shape() -> None:
    iris = data.load()
    assert iris.features.shape == (150, 4)
    assert iris.labels.shape == (150,)
    assert iris.class_names == ("setosa", "versicolor", "virginica")


def test_scaling_maps_min_to_minus_one_and_max_to_plus_one() -> None:
    iris = data.load()
    scaling = data.fit_scaling(iris.features)
    x = data.scale(iris.features, scaling)
    np.testing.assert_allclose(x.min(axis=0), -1.0, atol=1e-15)
    np.testing.assert_allclose(x.max(axis=0), 1.0, atol=1e-15)
    assert np.all(np.abs(x) <= 1.0 + 1e-15)


def test_scaling_is_affine_per_feature() -> None:
    scaling = data.Scaling(minimum=np.array([0.0, 2.0]), maximum=np.array([4.0, 3.0]))
    x = data.scale(np.array([[2.0, 2.5], [1.0, 2.0]]), scaling)
    np.testing.assert_allclose(x, [[0.0, 0.0], [-0.5, -1.0]])


def test_split_is_stratified_120_30() -> None:
    labels = data.load().labels
    train, test = data.split(labels, seed=0)
    assert len(train) == 120
    assert len(test) == 30
    assert np.bincount(labels[test]).tolist() == [10, 10, 10]
    assert set(train.tolist()).isdisjoint(test.tolist())
    assert sorted(np.concatenate([train, test]).tolist()) == list(range(150))


def test_split_is_repeatable() -> None:
    labels = data.load().labels
    a = data.split(labels, seed=0)
    b = data.split(labels, seed=0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
