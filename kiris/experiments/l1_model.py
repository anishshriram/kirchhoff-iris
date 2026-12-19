"""The L1 hidden neurons' model from measured parts, C2 fits and measured ref (Q14 M3-M4).

Q6 and DR-12: V_lin = -Rf * sum(v_r / R_r) + Vos * NG and h = max(V_lin, h_off),
with h_off = Vos while L2 isn't built (only Rf is on h). Line voltages, from ref:

- x1-x4: the readbacks at the rows (Q8);
- x1bar-x4bar: each inverter's C2 fit, gain * x + offset (DR-34, roadmap 6.5), since
  no x-bar line is read during a C4 sweep. Without a C2 fit the parts give the gain
  (-Rb / Ra) and the offset is taken as 0, and the result says so;
- GND: -ref, with ref's absolute level as read (Q6 bias lines). No L1 bias uses 5V,
  which a C4 sweep doesn't read; a model that needs it refuses.

Parts are placement.csv's measured ohms (Q15: nothing typed in); a position not yet
measured uses its nominal value, and the model lists it.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from kiris import circuit, paths, placement, weights_file
from kiris import positions as pos
from kiris.convert import FloatArray
from kiris.network import HIDDEN_NAMES, INPUT_NAMES


class L1ModelError(ValueError):
    """The model can't be built from placement.csv and the fits it was given."""


@dataclass(frozen=True)
class Inverter:
    """x-bar = gain * x + offset (V from ref), and where those numbers came from."""

    gain: float
    offset: float
    source: str  # a C2 run ID, or "parts"


@dataclass(frozen=True)
class L1Model:
    """Measured L1 parts and inverter fits."""

    positions: tuple[pos.Position, ...]  # L1 only
    ohms: Mapping[str, float]
    inverters: Mapping[str, Inverter]  # by line name, x1bar-x4bar
    unmeasured: tuple[str, ...] = field(default=())

    def lines(self, x: FloatArray, ref: FloatArray) -> dict[str, FloatArray]:
        """Every line an L1 neuron's resistor can end on, for inputs x (N, 4) and ref (N,)."""
        x = np.atleast_2d(x)
        found: dict[str, FloatArray] = {pos.GND: -np.asarray(ref, dtype=np.float64)}
        for k, name in enumerate(INPUT_NAMES):
            found[name] = x[:, k]
            inv = self.inverters[f"{name}bar"]
            found[f"{name}bar"] = inv.gain * x[:, k] + inv.offset
        return found

    def _stage(self, neuron: str) -> tuple[float, list[tuple[float, str]]]:
        rf: float | None = None
        inputs: list[tuple[float, str]] = []
        for p in self.positions:
            if p.opamp != f"L1.{neuron}":
                continue
            if p.role == pos.Role.FEEDBACK:
                rf = self.ohms[p.id]
            elif p.source == pos.FIVE_V:
                raise L1ModelError(f"{p.id} ends on 5V, which an L1 sweep doesn't read")
            else:
                inputs.append((self.ohms[p.id], p.source))
        if rf is None:
            raise L1ModelError(f"{neuron} has no Rf")
        return rf, inputs

    def v_lin(self, neuron: str, x: FloatArray, ref: FloatArray, vos: float) -> FloatArray:
        """V_lin of `neuron` (Q6) for inputs x (N, 4), absolute ref (N,) and its Vos."""
        rf, inputs = self._stage(neuron)
        line = self.lines(x, ref)
        return circuit.linear_stage(rf, [(r, line[s]) for r, s in inputs], vos)

    def h(self, neuron: str, x: FloatArray, ref: FloatArray, vos: float) -> FloatArray:
        """h relative to ref: max(V_lin, Vos), DR-12 with only Rf on h."""
        return circuit.rectify(self.v_lin(neuron, x, ref, vos), vos)

    def slope(self, neuron: str, swept: str) -> float:
        """dV_lin / dx_swept: -Rf / R through the normal row, -Rf / R * gain through x-bar."""
        rf, inputs = self._stage(neuron)
        total = 0.0
        for r, source in inputs:
            if source == swept:
                total -= rf / r
            elif source == f"{swept}bar":
                total -= rf / r * self.inverters[source].gain
        return total


def placement_ohms(rows: list[placement.Row]) -> tuple[dict[str, float], tuple[str, ...]]:
    """Measured ohms by position ID, nominal where not measured yet, and those IDs."""
    ohms: dict[str, float] = {}
    unmeasured: list[str] = []
    for row in rows:
        if row.board != "L1":
            continue
        if row.measured_ohms:
            ohms[row.position_id] = float(row.measured_ohms)
        else:
            ohms[row.position_id] = float(row.nominal_ohms)
            unmeasured.append(row.position_id)
    return ohms, tuple(unmeasured)


def l1_positions() -> tuple[pos.Position, ...]:
    """The L1 positions of weights.json (Q12)."""
    loaded = weights_file.load(paths.WEIGHTS_JSON)
    return pos.on_boards(pos.build(loaded.network, loaded.masks), ("L1",))


def build(
    positions: tuple[pos.Position, ...],
    ohms: Mapping[str, float],
    fits: Mapping[str, Inverter],
    unmeasured: tuple[str, ...] = (),
) -> L1Model:
    """The model; inverters without a C2 fit get the parts' gain and a zero offset."""
    missing = sorted({p.id for p in positions} - set(ohms))
    if missing:
        raise L1ModelError(f"no value for {missing}")
    inverters: dict[str, Inverter] = {}
    for name in pos.L1_INVERTERS:
        if name in fits:
            inverters[name] = fits[name]
        else:
            ra, rb = ohms[f"L1.{name}.ra"], ohms[f"L1.{name}.rb"]
            inverters[name] = Inverter(-rb / ra, 0.0, "parts")
    return L1Model(positions, dict(ohms), inverters, unmeasured)


def load(fits: Mapping[str, Inverter], rows: list[placement.Row] | None = None) -> L1Model:
    """The model from weights.json, placement.csv (or `rows`) and the C2 fits given."""
    ohms, unmeasured = placement_ohms(rows or placement.read(paths.PLACEMENT_CSV))
    return build(l1_positions(), ohms, fits, unmeasured)


def neuron_index(neuron: str) -> int:
    """Column of `neuron` in h1-h4."""
    return HIDDEN_NAMES.index(neuron)
