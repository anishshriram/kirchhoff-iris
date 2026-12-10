"""weights.json round trip and validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from kiris import weights_file as wf
from kiris.data import Scaling
from kiris.network import Network


def _model() -> wf.ModelFile:
    rng = np.random.default_rng(1)
    net = Network(
        w1=rng.normal(size=(4, 4)), b1=rng.normal(size=4),
        w2=rng.normal(size=(3, 4)), b2=rng.normal(size=3),
    )  # fmt: skip
    masks = wf.Masks(
        w1=rng.random((4, 4)) > 0.2, b1=np.ones(4, dtype=bool),
        w2=np.ones((3, 4), dtype=bool), b2=np.array([True, False, True]),
    )  # fmt: skip
    return wf.ModelFile(
        network=net,
        masks=masks,
        scaling=Scaling(
            minimum=np.array([4.3, 2.0, 1.0, 0.1]), maximum=np.array([7.9, 4.4, 6.9, 2.5])
        ),
        feature_names=("a", "b", "c", "d"),
        class_names=("setosa", "versicolor", "virginica"),
        seed=0,
        train_indices=np.arange(120, dtype=np.int64),
        test_indices=np.arange(120, 150, dtype=np.int64),
        info={"accuracy": {"test": 0.9}, "note": None},
    )


def test_round_trip_is_exact(tmp_path: Path) -> None:
    m = _model()
    path = tmp_path / "model" / "weights.json"
    wf.save(m, path)
    r = wf.load(path)
    for name in ("w1", "b1", "w2", "b2"):
        np.testing.assert_array_equal(getattr(r.network, name), getattr(m.network, name))
        np.testing.assert_array_equal(getattr(r.masks, name), getattr(m.masks, name))
    np.testing.assert_array_equal(r.scaling.minimum, m.scaling.minimum)
    np.testing.assert_array_equal(r.test_indices, m.test_indices)
    assert r.info == m.info
    assert r.class_names == m.class_names


def test_rejects_wrong_shape() -> None:
    doc = wf.to_json(_model())
    layers = doc["layers"]
    assert isinstance(layers, dict)
    l1 = layers["L1"]
    assert isinstance(l1, dict)
    l1["biases"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match=r"L1\.biases"):
        wf.from_json(json.loads(json.dumps(doc)))


def test_rejects_wrong_format() -> None:
    doc = wf.to_json(_model())
    doc["format_version"] = 99
    with pytest.raises(ValueError, match="format"):
        wf.from_json(doc)


def test_rejects_bool_as_number() -> None:
    doc = wf.to_json(_model())
    sc = doc["scaling"]
    assert isinstance(sc, dict)
    sc["min"] = [True, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match=r"scaling\.min"):
        wf.from_json(doc)
