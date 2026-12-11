"""Position IDs for every resistor, and the line each one connects to.

Implements decision Q12 (`<board>.<neuron>.<line>`, e.g. `L1.h2.x3bar`,
`L1.h2.bias`, `L2.y1.h4`) with the Q6 sign convention:

| Network quantity | Connects to | Resistance |
|---|---|---|
| w > 0 | inverted row (x-bar or h-bar) | 10k / |w| |
| w < 0 | normal row (x or h) | 10k / |w| |
| b > 0 | GND (-2.5 units) | 25k / |b| (Q4, derived) |
| b < 0 | 5V (+2.5 units) | 25k / |b| (Q4, derived) |

So a weight's line name already says which row it is on. Pruned parameters (mask
False, value exactly 0, Q4) have no part and so no position.

The parts that are not weights get IDs in the same format (derived, S2):
`<board>.<neuron>.rf` for the feedback resistor of a hidden or output neuron, and
`<board>.<inverter>.ra` (input) / `.rb` (feedback) for each inverter, after Q6's Ra
and Rb. The ref divider has no ID: the model takes the measured V_ref instead.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from kiris.network import HIDDEN_NAMES, INPUT_NAMES, OUTPUT_NAMES, FloatArray, Network
from kiris.weights_file import BoolArray, Masks

RF_OHMS = 10_000.0  # Q6: Rf of every neuron, and so the 10k in R_w = 10k / |w|
INVERTER_OHMS = 10_000.0  # Q6: inverters use two matched 10k resistors
BIAS_SCALE_OHMS = 25_000.0  # Q4 (derived): Rf x 2.5 V line / 1 unit, so R_bias = 25k / |b|

GND = "gnd"  # bias line for b > 0 (Q6)
FIVE_V = "5v"  # bias line for b < 0 (Q6)

L1_INVERTERS = tuple(f"{x}bar" for x in INPUT_NAMES)
L2_INVERTERS = tuple(f"{h}bar" for h in HIDDEN_NAMES)

# The 15 op-amp halves that compute a node, in evaluation order, named <board>.<stage>.
# The ref buffer and the two spare followers are not modelled: the model uses the
# measured V_ref, which already includes the buffer's offset (C3).
OPAMPS: tuple[str, ...] = (
    *(f"L1.{s}" for s in L1_INVERTERS),
    *(f"L1.{s}" for s in HIDDEN_NAMES),
    *(f"L2.{s}" for s in L2_INVERTERS),
    *(f"L2.{s}" for s in OUTPUT_NAMES),
)


class Role(StrEnum):
    """What a resistor does in its op-amp stage."""

    WEIGHT = "weight"
    BIAS = "bias"
    FEEDBACK = "feedback"  # Rf of a neuron, or Rb of an inverter
    INPUT = "input"  # Ra of an inverter


@dataclass(frozen=True)
class Position:
    """One resistor (a single part or a soldered pair, Q12) and where it goes.

    `opamp` is the stage whose (-) input the resistor connects to, `source` the line
    at its other end: an input or hidden row, an inverted row, `gnd`, `5v`, or (for a
    feedback resistor) the stage's own output node.
    """

    id: str
    board: str
    stage: str
    line: str
    role: Role
    source: str
    ideal_ohms: float

    @property
    def opamp(self) -> str:
        """The op-amp half (an entry of OPAMPS) this resistor belongs to."""
        return f"{self.board}.{self.stage}"


def _valid_ids() -> frozenset[str]:
    ids: set[str] = set()
    for board, inverters in (("L1", L1_INVERTERS), ("L2", L2_INVERTERS)):
        for inv in inverters:
            ids |= {f"{board}.{inv}.ra", f"{board}.{inv}.rb"}
    for board, neurons, rows in (
        ("L1", HIDDEN_NAMES, INPUT_NAMES),
        ("L2", OUTPUT_NAMES, HIDDEN_NAMES),
    ):
        for n in neurons:
            ids |= {f"{board}.{n}.rf", f"{board}.{n}.bias"}
            ids |= {f"{board}.{n}.{r}" for r in rows} | {f"{board}.{n}.{r}bar" for r in rows}
    return frozenset(ids)


VALID_IDS: frozenset[str] = _valid_ids()
_ID_PATTERN = re.compile(r"^([^.]+)\.([^.]+)\.([^.]+)$")


def format_position_id(board: str, stage: str, line: str) -> str:
    """Build a position ID, rejecting any that is not a real place on L1 or L2 (Q12)."""
    pid = f"{board}.{stage}.{line}"
    if pid not in VALID_IDS:
        raise ValueError(f"not a valid position ID: {pid!r}")
    return pid


def parse_position_id(pid: str) -> tuple[str, str, str]:
    """Split a position ID into (board, neuron or inverter, line); reject invalid IDs."""
    match = _ID_PATTERN.match(pid)
    if match is None or pid not in VALID_IDS:
        raise ValueError(f"not a valid position ID: {pid!r}")
    return match.group(1), match.group(2), match.group(3)


def weight_line(row: str, w: float) -> str:
    """The row a weight resistor connects to (Q6): w > 0 inverted row, w < 0 normal row."""
    if w > 0:
        return f"{row}bar"  # Q6: positive weight connects to the inverted row
    if w < 0:
        return row
    raise ValueError(f"weight from {row} is zero: a pruned weight has no part")


def bias_line(b: float) -> str:
    """The supply line a bias resistor connects to (Q6): b > 0 GND, b < 0 5V."""
    if b > 0:
        return GND  # Q6: GND is -2.5 units from ref, so current flows out and z rises
    if b < 0:
        return FIVE_V
    raise ValueError("bias is zero: a pruned bias has no part")


def _check_mask(name: str, values: FloatArray, mask: BoolArray) -> None:
    if not np.array_equal(values != 0.0, mask):
        raise ValueError(f"{name}: mask disagrees with the zero entries (Q4 pruning)")


def _position(board: str, stage: str, line: str, role: Role, source: str, ohms: float) -> Position:
    return Position(format_position_id(board, stage, line), board, stage, line, role, source, ohms)


def _inverters(board: str, inverters: tuple[str, ...], rows: tuple[str, ...]) -> list[Position]:
    out: list[Position] = []
    for inv, row in zip(inverters, rows, strict=True):
        out.append(_position(board, inv, "ra", Role.INPUT, row, INVERTER_OHMS))
        out.append(_position(board, inv, "rb", Role.FEEDBACK, inv, INVERTER_OHMS))
    return out


def _neurons(
    board: str, neurons: tuple[str, ...], rows: tuple[str, ...], w: FloatArray, b: FloatArray
) -> list[Position]:
    out: list[Position] = []
    for j, n in enumerate(neurons):
        out.append(_position(board, n, "rf", Role.FEEDBACK, n, RF_OHMS))
        bias = float(b[j])
        if bias != 0.0:
            ohms = BIAS_SCALE_OHMS / abs(bias)  # Q4 (derived): R_bias = 25k / |b|
            out.append(_position(board, n, "bias", Role.BIAS, bias_line(bias), ohms))
        for i, row in enumerate(rows):
            weight = float(w[j, i])
            if weight == 0.0:
                continue
            line = weight_line(row, weight)
            ohms = RF_OHMS / abs(weight)  # Q6: R_w = 10k / |w|
            out.append(_position(board, n, line, Role.WEIGHT, line, ohms))
    return out


def build(network: Network, masks: Masks) -> tuple[Position, ...]:
    """Every resistor of L1 and L2 with its ideal value, in op-amp evaluation order.

    Raises ValueError if a mask disagrees with the zeros of the network.
    """
    _check_mask("w1", network.w1, masks.w1)
    _check_mask("b1", network.b1, masks.b1)
    _check_mask("w2", network.w2, masks.w2)
    _check_mask("b2", network.b2, masks.b2)
    return (
        *_inverters("L1", L1_INVERTERS, INPUT_NAMES),
        *_neurons("L1", HIDDEN_NAMES, INPUT_NAMES, network.w1, network.b1),
        *_inverters("L2", L2_INVERTERS, HIDDEN_NAMES),
        *_neurons("L2", OUTPUT_NAMES, HIDDEN_NAMES, network.w2, network.b2),
    )


def on_boards(positions: tuple[Position, ...], boards: Collection[str]) -> tuple[Position, ...]:
    """Only the positions on the given boards, e.g. ("L1",) while L2 isn't built yet."""
    unknown = set(boards) - {"L1", "L2"}
    if unknown:
        raise ValueError(f"unknown boards {sorted(unknown)}; model boards are L1 and L2")
    return tuple(p for p in positions if p.board in boards)
