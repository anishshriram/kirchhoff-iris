"""The committed data/model/weights.json obeys Q3/Q4 and its stored results are true.

Checks the artifact itself (no retraining), so CI verifies the network that every
later stage reads.
"""

import numpy as np
import pytest

from kiris import data, paths
from kiris import network as nw
from kiris import weights_file as wf


@pytest.fixture(scope="module")
def model() -> wf.ModelFile:
    return wf.load(paths.WEIGHTS_JSON)


@pytest.fixture(scope="module")
def x_all(model: wf.ModelFile) -> nw.FloatArray:
    return data.scale(data.load().features, model.scaling)


def _weights(model: wf.ModelFile) -> nw.FloatArray:
    return np.concatenate([model.network.w1.ravel(), model.network.w2.ravel()])


def _biases(model: wf.ModelFile) -> nw.FloatArray:
    return np.concatenate([model.network.b1, model.network.b2])


def test_weight_limits(model: wf.ModelFile) -> None:
    w = np.abs(_weights(model))
    assert w.max() <= 2.0  # Q4
    assert np.all((w == 0.0) | (w >= 0.02))  # Q4 pruning


def test_bias_limits(model: wf.ModelFile) -> None:
    b = np.abs(_biases(model))
    assert np.all((b == 0.0) | ((b >= 0.05) & (b <= 5.0)))  # Q4 (derived)


def test_masks_match_zeros(model: wf.ModelFile) -> None:
    for name in ("w1", "b1", "w2", "b2"):
        values, mask = getattr(model.network, name), getattr(model.masks, name)
        np.testing.assert_array_equal(values != 0.0, mask)


def test_scaling_is_full_dataset_min_max(model: wf.ModelFile) -> None:
    iris = data.load()
    expected = data.fit_scaling(iris.features)
    np.testing.assert_array_equal(model.scaling.minimum, expected.minimum)
    np.testing.assert_array_equal(model.scaling.maximum, expected.maximum)
    assert model.class_names == iris.class_names


def test_split_matches_seed(model: wf.ModelFile) -> None:
    train, test = data.split(data.load().labels, model.seed)
    np.testing.assert_array_equal(model.train_indices, train)
    np.testing.assert_array_equal(model.test_indices, test)


def test_every_node_within_limit_on_all_150(model: wf.ModelFile, x_all: nw.FloatArray) -> None:
    worst = nw.max_abs_nodes(nw.forward(model.network, x_all))
    assert max(worst.values()) <= nw.NODE_LIMIT  # Q3, S1 gate


def test_stored_results_are_true(model: wf.ModelFile, x_all: nw.FloatArray) -> None:
    labels = data.load().labels
    acc = model.info["accuracy"]
    assert isinstance(acc, dict)
    assert acc["train"] == nw.accuracy(
        model.network, x_all[model.train_indices], labels[model.train_indices]
    )
    assert acc["test"] == nw.accuracy(
        model.network, x_all[model.test_indices], labels[model.test_indices]
    )
    assert acc["all"] == nw.accuracy(model.network, x_all, labels)
    nodes = model.info["max_abs_node"]
    assert isinstance(nodes, dict)
    # Matrix products differ in the last bit between BLAS builds (macOS vs Linux CI).
    recomputed = nw.max_abs_nodes(nw.forward(model.network, x_all))
    assert nodes["per_node"] == pytest.approx(recomputed, rel=0, abs=1e-12)
