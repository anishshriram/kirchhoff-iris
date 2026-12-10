"""The Iris dataset, scaled to network input units, and the train/test split.

Q3: each feature is min-max scaled from its full-dataset min/max to [-1, +1]
network units (1 unit = 1 V from ref), so the DACs output 1.5-3.5 V.
Q4 (derived): a stratified 120/30 split with a fixed seed gives the reported
software accuracy; the hardware runs all 150 flowers.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_TEST = 30


@dataclass(frozen=True)
class IrisData:
    """Raw Iris features (cm), class labels, and their names."""

    features: FloatArray  # shape (150, 4)
    labels: IntArray  # shape (150,), 0 = setosa, 1 = versicolor, 2 = virginica
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class Scaling:
    """Per-feature min and max used to map raw features onto [-1, +1] (Q3)."""

    minimum: FloatArray
    maximum: FloatArray


def load() -> IrisData:
    """Load the 150-flower Iris dataset bundled with scikit-learn (no download)."""
    bunch = load_iris()
    return IrisData(
        features=np.asarray(bunch.data, dtype=np.float64),
        labels=np.asarray(bunch.target, dtype=np.int64),
        feature_names=tuple(str(n) for n in bunch.feature_names),
        class_names=tuple(str(n) for n in bunch.target_names),
    )


def fit_scaling(features: FloatArray) -> Scaling:
    """Take each feature's min and max over the full dataset (Q3)."""
    return Scaling(minimum=features.min(axis=0), maximum=features.max(axis=0))


def scale(features: FloatArray, scaling: Scaling) -> FloatArray:
    """Map raw features to network units: min -> -1, max -> +1 (Q3)."""
    span = scaling.maximum - scaling.minimum
    result: FloatArray = 2.0 * (features - scaling.minimum) / span - 1.0
    return result


def split(labels: IntArray, seed: int, n_test: int = N_TEST) -> tuple[IntArray, IntArray]:
    """Return sorted (train, test) flower indices for a stratified split (Q4, derived)."""
    indices = np.arange(labels.shape[0], dtype=np.int64)
    train, test = train_test_split(
        indices, test_size=n_test, stratify=labels, random_state=seed, shuffle=True
    )
    return np.sort(np.asarray(train, dtype=np.int64)), np.sort(np.asarray(test, dtype=np.int64))
