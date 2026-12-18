"""Op-amp-by-op-amp model of L1 and L2: every node voltage from parts and offsets.

Implements the decision Q6 circuit-model equations, with DR-12 for the
rectifier's off state. All voltages are relative to
ref, in volts (= network units, Q3). For each op-amp half, the sum runs over the
resistors on its (-) node; v_r is the voltage of the line resistor r connects to:

- noise gain NG = 1 + Rf * sum(1 / R_r)
- linear stage V_lin = -Rf * sum(v_r / R_r) + Vos * NG
- inverter: x-bar (or h-bar) = V_lin with input Ra and feedback Rb
- output neuron: y = V_lin
- hidden neuron (precision rectifier, DR-12): h = max(V_lin, h_off). With D2
  off, h is held only by the resistors on it (its own Rf, the h-bar inverter's
  Ra, the normal-row L2 weights), each ending at an op-amp (-) input at ref +
  that op-amp's Vos, so h_off = sum(G_i * Vos_i) / sum(G_i). With nothing but
  Rf on h (L1 alone, BENCH) this is Q6's h = Vos.
- bias lines: v(GND) = -V_ref, v(5V) = V_5V - V_ref

Two optional terms (DR-28), both off by default: a finite open-loop gain A for every
half, which divides each stage by (1 + NG / A) and, in a conducting hidden neuron,
adds -Vd2 * NG / A for D2's drop; and a diode reverse current I_L, which a conducting
neuron's D1 injects into its (-) node (-Rf * I_L on h) and an off neuron's D2 draws
from h (-I_L * R_off, R_off = all the resistors on h in parallel). Otherwise the
op-amps are ideal apart from Vos (no bias current), the diodes are ideal switches,
and the lines have zero source resistance. With
ideal parts (exact resistors, Vos = 0, V_ref = 2.5 V, V_5V = 5.0 V) the
model equals the abstract network exactly (S2, Q14). Later model levels (Q14
M2-M5) use the same equations with nominal or measured values.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from kiris import positions as pos
from kiris.network import HIDDEN_NAMES, INPUT_NAMES, N_INPUTS, OUTPUT_NAMES, FloatArray, Nodes

V_REF_NOMINAL = 2.5  # Q3: ref is 5V / 2 from the divider on L1
V_5V_NOMINAL = 5.0
D2_DROP = 0.6  # DR-6: the hidden op-amp pin sits about 0.6 V above h (matters only if A is finite)


@dataclass(frozen=True)
class CircuitParams:
    """Everything the model needs besides the inputs.

    `ohms` holds every resistor by position ID, `vos` the input offset (V) of each of
    the 15 op-amp halves in `positions.OPAMPS`, and `v_ref` / `v_5v` the absolute
    ref and supply voltages (V).
    """

    ohms: Mapping[str, float]
    vos: Mapping[str, float]
    v_ref: float = V_REF_NOMINAL
    v_5v: float = V_5V_NOMINAL
    aol: float = math.inf  # DR-28: open-loop gain of every half (V/V)
    diode_leak: float = 0.0  # DR-28: 1N4148 reverse current (A)
    d2_drop: float = D2_DROP  # DR-28: D2's forward drop when conducting (V)


def ideal_params(positions: Iterable[pos.Position]) -> CircuitParams:
    """Exact resistor values, no offsets, nominal ref and 5V: model level M1 (Q14)."""
    return CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
    )


def linear_stage(
    rf: float,
    inputs: Iterable[tuple[float, FloatArray]],
    vos: float,
    aol: float = math.inf,
    inject: float = 0.0,
    drop: float = 0.0,
) -> FloatArray:
    """Q6: V_lin = -Rf * sum(v_r / R_r) + Vos * NG, with NG = 1 + Rf * sum(1 / R_r).

    `inputs` holds (R_r, v_r) for each resistor on the (-) node except the feedback one.
    DR-28: `inject` is a current into the (-) node (-Rf * inject), `drop` a diode between
    the op-amp pin and the stage's output; with a finite open-loop gain `aol`, KCL and
    pin = aol * (Vos - V(-)) give (V_lin - drop * NG / aol) / (1 + NG / aol).
    """
    current: FloatArray = np.zeros(1)
    conductance = 0.0
    for ohms, volts in inputs:
        current = current + volts / ohms
        conductance += 1.0 / ohms
    noise_gain = 1.0 + rf * conductance
    ideal = -rf * (current + inject) + vos * noise_gain
    loop = noise_gain / aol  # 0 for an ideal op-amp
    result: FloatArray = np.asarray((ideal - drop * loop) / (1.0 + loop), dtype=np.float64)
    return result


def off_level(loads: Iterable[tuple[float, float]]) -> float:
    """DR-12: the voltage h rests at when D2 is off.

    `loads` holds (R_i, V_i) for every resistor with one end on h, V_i being the
    voltage at its other end (an op-amp (-) input, so ref + that op-amp's Vos).
    Returns the conductance-weighted mean sum(V_i / R_i) / sum(1 / R_i).
    """
    current = 0.0
    conductance = 0.0
    for ohms, volts in loads:
        current += volts / ohms
        conductance += 1.0 / ohms
    if conductance == 0.0:
        raise ValueError("h has no resistor on it")
    return current / conductance


def rectify(v_lin: FloatArray, h_off: float) -> FloatArray:
    """Hidden neuron output (Q6, DR-12): h = max(V_lin, h_off).

    With D2 on, KCL at the (-) node gives h = V_lin whatever else loads h; the two
    branches meet where V_lin = h_off.
    """
    return np.maximum(v_lin, h_off)


def hidden_off_level(
    name: str, positions: tuple[pos.Position, ...], params: CircuitParams
) -> float:
    """h_off for hidden neuron `name` (e.g. "h2") from the parts fitted on it (DR-12).

    Every resistor whose source line is h (its Rf, the h-bar inverter's Ra, each
    normal-row L2 weight) ends at the (-) input of the op-amp it belongs to.
    """
    loads = [(params.ohms[p.id], params.vos[p.opamp]) for p in positions if p.source == name]
    # DR-28: the reverse-biased D2 draws I_L out of h through everything on it.
    r_off = 1.0 / sum(1.0 / ohms for ohms, _ in loads) if loads else 0.0
    return off_level(loads) - params.diode_leak * r_off


def _check(positions: tuple[pos.Position, ...], params: CircuitParams) -> None:
    ids = {p.id for p in positions}
    if set(params.ohms) != ids:
        missing, extra = sorted(ids - set(params.ohms)), sorted(set(params.ohms) - ids)
        raise ValueError(
            f"resistances do not match the positions: missing {missing}, extra {extra}"
        )
    needed = {p.opamp for p in positions}
    if not needed <= set(params.vos) <= set(pos.OPAMPS):
        missing, extra = sorted(needed - set(params.vos)), sorted(set(params.vos) - set(pos.OPAMPS))
        raise ValueError(f"vos must cover every fitted op-amp: missing {missing}, unknown {extra}")


def _stage(
    opamp: str,
    positions: tuple[pos.Position, ...],
    params: CircuitParams,
    lines: Mapping[str, FloatArray],
) -> FloatArray:
    """V_lin of one op-amp half; NaN for every input if none of its parts is fitted."""
    shape = lines[pos.GND].shape
    if not any(p.opamp == opamp for p in positions):
        return np.full(shape, np.nan)  # stage not built (e.g. L2 during the L1 stage)
    rf: float | None = None
    inputs: list[tuple[float, FloatArray]] = []
    for p in positions:
        if p.opamp != opamp:
            continue
        if p.role == pos.Role.FEEDBACK:
            rf = params.ohms[p.id]
        else:
            inputs.append((params.ohms[p.id], lines[p.source]))
    if rf is None:
        # Without feedback the stage is an open-loop comparator, not anything Q6 models.
        raise ValueError(f"op-amp {opamp} has no feedback resistor")
    hidden = opamp.split(".")[1] in HIDDEN_NAMES  # D1 leaks into (-), D2 sits before h
    v_lin = linear_stage(
        rf,
        inputs,
        params.vos[opamp],
        params.aol,
        params.diode_leak if hidden else 0.0,
        params.d2_drop if hidden else 0.0,
    )
    # A neuron whose weights and bias are all pruned still has an output: Vos * NG.
    return np.broadcast_to(v_lin, shape).copy()


def simulate(positions: tuple[pos.Position, ...], params: CircuitParams, x: FloatArray) -> Nodes:
    """Every node for inputs x (N, 4), in volts relative to ref, stage by stage.

    x is the input rows' voltage relative to ref (the DAC outputs as read back at the
    row, Q8). The returned z is each hidden stage's V_lin. Only the given positions
    are fitted: pass `positions.on_boards(..., ("L1",))` to model L1 before L2 is
    built (DR-12); nodes of op-amps with no parts are NaN.
    """
    _check(positions, params)
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[1] != N_INPUTS:
        raise ValueError(f"x must have {N_INPUTS} columns, got shape {x.shape}")
    n = x.shape[0]
    lines: dict[str, FloatArray] = {
        pos.GND: np.full(n, -params.v_ref),
        pos.FIVE_V: np.full(n, params.v_5v - params.v_ref),
    }
    for i, name in enumerate(INPUT_NAMES):
        lines[name] = x[:, i]
    for name in pos.L1_INVERTERS:
        lines[name] = _stage(f"L1.{name}", positions, params, lines)
    z: dict[str, FloatArray] = {}
    for name in HIDDEN_NAMES:
        opamp = f"L1.{name}"
        z[name] = _stage(opamp, positions, params, lines)
        built = any(p.opamp == opamp for p in positions)
        lines[name] = (
            rectify(z[name], hidden_off_level(name, positions, params)) if built else z[name]
        )
    for name in pos.L2_INVERTERS:
        lines[name] = _stage(f"L2.{name}", positions, params, lines)
    for name in OUTPUT_NAMES:
        lines[name] = _stage(f"L2.{name}", positions, params, lines)

    def cols(names: Iterable[str], source: Mapping[str, FloatArray]) -> FloatArray:
        return np.column_stack([source[k] for k in names])

    return Nodes(
        x=x,
        xbar=cols(pos.L1_INVERTERS, lines),
        z=cols(HIDDEN_NAMES, z),
        h=cols(HIDDEN_NAMES, lines),
        hbar=cols(pos.L2_INVERTERS, lines),
        y=cols(OUTPUT_NAMES, lines),
    )
