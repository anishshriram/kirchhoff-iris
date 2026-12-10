"""The abstract 4 -> 4 -> 3 ReLU network and the value of every named node.

This is model level M1 (Q14): ideal trained weights, no circuit. All values
are network units, i.e. volts relative to ref (Q3). Node names follow the
lines of Q12: inputs x1-x4, input inverters x1bar-x4bar, hidden
pre-activations z1-z4, hidden outputs h1-h4, hidden inverters h1bar-h4bar,
outputs y1-y3. The circuit model (S2) must reproduce these exactly with ideal
parts. Q6: the winning class is the highest output, with no sign flip.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_INPUTS = 4
N_HIDDEN = 4
N_OUTPUTS = 3

# Q3: every signal node stays within +/-1.5 units (1.0-4.0 V); DR-6 scopes this to signal nodes.
NODE_LIMIT = 1.5

INPUT_NAMES = tuple(f"x{i + 1}" for i in range(N_INPUTS))
HIDDEN_NAMES = tuple(f"h{j + 1}" for j in range(N_HIDDEN))
OUTPUT_NAMES = tuple(f"y{k + 1}" for k in range(N_OUTPUTS))


@dataclass(frozen=True)
class Network:
    """Weights and biases in network units.

    w1[j, i] is the weight from input x(i+1) to hidden neuron h(j+1);
    w2[k, j] is the weight from h(j+1) to output y(k+1).
    """

    w1: FloatArray  # (4, 4)
    b1: FloatArray  # (4,)
    w2: FloatArray  # (3, 4)
    b2: FloatArray  # (3,)

    def __post_init__(self) -> None:
        shapes = {
            "w1": (self.w1.shape, (N_HIDDEN, N_INPUTS)),
            "b1": (self.b1.shape, (N_HIDDEN,)),
            "w2": (self.w2.shape, (N_OUTPUTS, N_HIDDEN)),
            "b2": (self.b2.shape, (N_OUTPUTS,)),
        }
        for name, (got, want) in shapes.items():
            if got != want:
                raise ValueError(f"{name} has shape {got}, expected {want}")


@dataclass(frozen=True)
class Nodes:
    """Every node of the network for a batch of N inputs; each array has N rows."""

    x: FloatArray  # (N, 4)
    xbar: FloatArray  # (N, 4)
    z: FloatArray  # (N, 4)
    h: FloatArray  # (N, 4)
    hbar: FloatArray  # (N, 4)
    y: FloatArray  # (N, 3)

    def named(self) -> dict[str, FloatArray]:
        """Return each node's column keyed by its Q12 line name (x1, x1bar, z1, h1, ..., y3)."""
        out: dict[str, FloatArray] = {}
        for i, name in enumerate(INPUT_NAMES):
            out[name] = self.x[:, i]
            out[f"{name}bar"] = self.xbar[:, i]
        for j, name in enumerate(HIDDEN_NAMES):
            out[f"z{j + 1}"] = self.z[:, j]
            out[name] = self.h[:, j]
            out[f"{name}bar"] = self.hbar[:, j]
        for k, name in enumerate(OUTPUT_NAMES):
            out[name] = self.y[:, k]
        return out

    def limited(self) -> dict[str, FloatArray]:
        """Nodes held within +/-NODE_LIMIT by training (Q3, Q4): all except the inputs.

        Inputs are within +/-1 by construction (Q3 scaling).
        """
        return {k: v for k, v in self.named().items() if k not in INPUT_NAMES}


def forward(net: Network, x: FloatArray) -> Nodes:
    """Evaluate every node for inputs x of shape (N, 4) in network units."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    z = x @ net.w1.T + net.b1
    h = np.maximum(z, 0.0)
    y = h @ net.w2.T + net.b2
    return Nodes(x=x, xbar=-x, z=z, h=h, hbar=-h, y=y)


def predict(y: FloatArray) -> IntArray:
    """Winning class per row: the highest output (Q6)."""
    return np.asarray(np.argmax(y, axis=1), dtype=np.int64)


def accuracy(net: Network, x: FloatArray, labels: IntArray) -> float:
    """Fraction of rows whose predicted class equals the label."""
    return float(np.mean(predict(forward(net, x).y) == labels))


def max_abs_nodes(nodes: Nodes) -> dict[str, float]:
    """Largest |value| of each limited node over the batch."""
    return {k: float(np.max(np.abs(v))) for k, v in nodes.limited().items()}
