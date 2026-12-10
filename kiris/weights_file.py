"""Reading and writing `data/model/weights.json`, the network's source of truth (Q4, Q15).

The file holds the trained weights and biases, the prune masks, the Q3 input
scaling, the seed and split, and a free-form `info` block (provenance,
training settings, accuracy, max |node|). Loading checks every field's type
and shape, so later stages fail loudly on a malformed file. Floats are written
with full precision and read back bit for bit.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from kiris.data import Scaling
from kiris.network import (
    HIDDEN_NAMES,
    INPUT_NAMES,
    N_HIDDEN,
    N_INPUTS,
    N_OUTPUTS,
    OUTPUT_NAMES,
    Network,
)

JsonValue: TypeAlias = "bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None"

FORMAT = "kiris-weights"
FORMAT_VERSION = 1

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Masks:
    """True where a parameter is kept, False where it is pruned to zero (Q4)."""

    w1: BoolArray
    b1: BoolArray
    w2: BoolArray
    b2: BoolArray


@dataclass(frozen=True)
class ModelFile:
    """Everything stored in weights.json."""

    network: Network
    masks: Masks
    scaling: Scaling
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    seed: int
    train_indices: IntArray
    test_indices: IntArray
    info: dict[str, JsonValue] = field(default_factory=dict)


def _floats(a: FloatArray) -> JsonValue:
    return [float(v) for v in a] if a.ndim == 1 else [_floats(row) for row in a]


def _bools(a: BoolArray) -> JsonValue:
    return [bool(v) for v in a] if a.ndim == 1 else [_bools(row) for row in a]


def _layer(
    neurons: tuple[str, ...], inputs: tuple[str, ...], w: FloatArray, b: FloatArray,
    wm: BoolArray, bm: BoolArray,
) -> dict[str, JsonValue]:  # fmt: skip
    return {
        "neurons": list(neurons),
        "inputs": list(inputs),
        "weights": _floats(w),
        "biases": _floats(b),
        "weight_mask": _bools(wm),
        "bias_mask": _bools(bm),
    }


def to_json(model: ModelFile) -> dict[str, JsonValue]:
    """Convert a ModelFile to the JSON document stored on disk."""
    net, m = model.network, model.masks
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "seed": model.seed,
        "features": list(model.feature_names),
        "classes": list(model.class_names),
        "scaling": {"min": _floats(model.scaling.minimum), "max": _floats(model.scaling.maximum)},
        "layers": {
            "L1": _layer(HIDDEN_NAMES, INPUT_NAMES, net.w1, net.b1, m.w1, m.b1),
            "L2": _layer(OUTPUT_NAMES, HIDDEN_NAMES, net.w2, net.b2, m.w2, m.b2),
        },
        "split": {
            "train": [int(i) for i in model.train_indices],
            "test": [int(i) for i in model.test_indices],
        },
        "info": model.info,
    }


def save(model: ModelFile, path: Path) -> None:
    """Write weights.json (indented, trailing newline) creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_json(model), indent=2) + "\n", encoding="utf-8")


def _obj(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    return {str(k): v for k, v in value.items()}


def _array(value: object, shape: tuple[int, ...], kind: type, where: str) -> list[object]:
    flat: list[object] = []

    def walk(v: object, dims: tuple[int, ...]) -> None:
        if not dims:
            ok = isinstance(v, bool) if kind is bool else (
                isinstance(v, int | float) and not isinstance(v, bool)
            )  # fmt: skip
            if not ok:
                raise ValueError(f"{where}: expected {kind.__name__} values")
            flat.append(v)
            return
        if not isinstance(v, list) or len(v) != dims[0]:
            raise ValueError(f"{where}: expected shape {shape}")
        for item in v:
            walk(item, dims[1:])

    walk(value, shape)
    return flat


def _float_array(value: object, shape: tuple[int, ...], where: str) -> FloatArray:
    return np.array(_array(value, shape, float, where), dtype=np.float64).reshape(shape)


def _bool_array(value: object, shape: tuple[int, ...], where: str) -> BoolArray:
    return np.array(_array(value, shape, bool, where), dtype=np.bool_).reshape(shape)


def _names(value: object, n: int, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) != n or not all(isinstance(s, str) for s in value):
        raise ValueError(f"{where}: expected {n} strings")
    return tuple(str(s) for s in value)


def _indices(value: object, where: str) -> IntArray:
    if not isinstance(value, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in value
    ):
        raise ValueError(f"{where}: expected a list of integers")
    return np.array(value, dtype=np.int64)


def _json(value: object, where: str) -> JsonValue:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list):
        return [_json(v, where) for v in value]
    if isinstance(value, dict):
        return {str(k): _json(v, where) for k, v in value.items()}
    raise ValueError(f"{where}: not a JSON value")


def from_json(doc: object) -> ModelFile:
    """Validate a parsed weights.json document and build a ModelFile."""
    d = _obj(doc, "weights.json")
    if d.get("format") != FORMAT or d.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"weights.json: expected format {FORMAT} v{FORMAT_VERSION}")
    seed = d.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("weights.json: seed must be an integer")
    layers = _obj(d.get("layers"), "layers")
    l1, l2 = _obj(layers.get("L1"), "layers.L1"), _obj(layers.get("L2"), "layers.L2")
    if (
        _names(l1.get("neurons"), N_HIDDEN, "L1.neurons") != HIDDEN_NAMES
        or _names(l2.get("neurons"), N_OUTPUTS, "L2.neurons") != OUTPUT_NAMES
    ):
        raise ValueError("weights.json: unexpected neuron names")
    sh1, sh2 = (N_HIDDEN, N_INPUTS), (N_OUTPUTS, N_HIDDEN)
    network = Network(
        w1=_float_array(l1.get("weights"), sh1, "L1.weights"),
        b1=_float_array(l1.get("biases"), (N_HIDDEN,), "L1.biases"),
        w2=_float_array(l2.get("weights"), sh2, "L2.weights"),
        b2=_float_array(l2.get("biases"), (N_OUTPUTS,), "L2.biases"),
    )
    masks = Masks(
        w1=_bool_array(l1.get("weight_mask"), sh1, "L1.weight_mask"),
        b1=_bool_array(l1.get("bias_mask"), (N_HIDDEN,), "L1.bias_mask"),
        w2=_bool_array(l2.get("weight_mask"), sh2, "L2.weight_mask"),
        b2=_bool_array(l2.get("bias_mask"), (N_OUTPUTS,), "L2.bias_mask"),
    )
    sc = _obj(d.get("scaling"), "scaling")
    scaling = Scaling(
        minimum=_float_array(sc.get("min"), (N_INPUTS,), "scaling.min"),
        maximum=_float_array(sc.get("max"), (N_INPUTS,), "scaling.max"),
    )
    sp = _obj(d.get("split"), "split")
    info = _json(d.get("info", {}), "info")
    if not isinstance(info, dict):
        raise ValueError("weights.json: info must be an object")
    return ModelFile(
        network=network,
        masks=masks,
        scaling=scaling,
        feature_names=_names(d.get("features"), N_INPUTS, "features"),
        class_names=_names(d.get("classes"), N_OUTPUTS, "classes"),
        seed=seed,
        train_indices=_indices(sp.get("train"), "split.train"),
        test_indices=_indices(sp.get("test"), "split.test"),
        info=info,
    )


def load(path: Path) -> ModelFile:
    """Read and validate weights.json."""
    return from_json(json.loads(path.read_text(encoding="utf-8")))
