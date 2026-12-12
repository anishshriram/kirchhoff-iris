"""S4 on an L1 slice with ideal parts (Q14 S4, DR-6; owner, plan question 3): D-F.

The hidden neuron is HIDDEN (the heaviest load on h: Rf, the h-bar inverter's Ra
and L2.y2.h2, 2.5 kohm in all), driven by its own inputs through real inverters on
its inverted rows. The S2 model (`kiris.circuit`, M1) gives every node exactly.

D. Step recovery: whole flower to flower (lowest to highest h) and across the kink.
E. Every flower as an operating point: h against the model; DR-6 headroom at the
   largest h; signal nodes within 1-4 V.
F. The inverter with the heaviest row load: gain, offset and output range over +-1 V.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import circuit, data, ltspice, network, paths, weights_file
from kiris import positions as pos
from kiris.convert import FloatArray
from kiris.experiments import s4_analysis
from kiris.experiments.s4_cases import SUPPLY_V, SWEEP_NODE, l1_netlist, pwl, step_table
from kiris.spice import REF_NODE, out_node

HIDDEN = "h2"
KINK_STEP_V = 0.020  # z either side of the kink for the small steps
HOLD_S = 3e-3
RISE_S = 1e-6
INVERTER_SWEEP_V = 1.0  # Q3: inputs span +-1 V


@dataclass(frozen=True)
class Slice:
    """The network, its positions and the flowers' inputs and M1 nodes."""

    positions: tuple[pos.Position, ...]
    x: FloatArray  # (150, 4), V from ref
    nodes: network.Nodes
    hidden: int  # column of HIDDEN
    inverters: tuple[str, ...]  # the inverted rows HIDDEN uses


def load_slice() -> Slice:
    """weights.json, the 150 flowers scaled as in training (Q3), and their M1 nodes."""
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    x = data.scale(data.load().features, model.scaling)
    nodes = circuit.simulate(positions, circuit.ideal_params(positions), x)
    rows = sorted({p.source for p in positions if p.opamp == f"L1.{HIDDEN}"})
    return Slice(
        positions,
        x,
        nodes,
        network.HIDDEN_NAMES.index(HIDDEN),
        tuple(r for r in rows if r.endswith("bar")),
    )


def v(tr: ltspice.Traces, n: str) -> FloatArray:
    """Node n relative to ref."""
    return tr[f"V({n})"] - tr[f"V({REF_NODE})"]


@dataclass
class Flowers:
    """Analysis E."""

    h: FloatArray  # simulated h, every flower
    model_h: FloatArray
    out: FloatArray  # hidden op-amp output pin, V from ref
    max_dev_mv: float  # max |h - model| over all flowers
    top: int  # flower with the largest model h
    top_h_minus_v_lin_mv: float
    out_max_abs_v: float
    headroom_v: float  # 5V minus the largest output pin voltage
    signal_ranges: dict[str, tuple[float, float]]  # absolute min, max of each signal node


def flowers(found: ltspice.Setup, folder: Path, s: Slice) -> Flowers:
    """All 150 flowers as stepped operating points."""
    inputs = [step_table(s.x[:, i]) for i in range(network.N_INPUTS)]
    net = l1_netlist(s.positions, (HIDDEN,), s.inverters, inputs, f"L1 {HIDDEN}, 150 flowers")
    net.directives += [".param n=1", f".step param n 1 {len(s.x)} 1", ".op"]
    tr = ltspice.run(found, net.text(), folder, f"flowers_{HIDDEN}")[0]
    h, out = v(tr, HIDDEN), v(tr, out_node(f"L1.{HIDDEN}"))
    model_h, model_z = s.nodes.h[:, s.hidden], s.nodes.z[:, s.hidden]
    top = int(np.argmax(model_h))
    out_abs = tr[f"V({out_node(f'L1.{HIDDEN}')})"]
    signals = [*network.INPUT_NAMES, *s.inverters, HIDDEN]
    ranges = {n: (float(np.min(tr[f"V({n})"])), float(np.max(tr[f"V({n})"]))) for n in signals}
    return Flowers(
        h=h,
        model_h=model_h,
        out=out,
        max_dev_mv=s4_analysis.max_abs_mv(h, model_h),
        top=top,
        top_h_minus_v_lin_mv=float((h[top] - model_z[top]) * 1e3),
        out_max_abs_v=float(np.max(out_abs)),
        headroom_v=float(SUPPLY_V - np.max(out_abs)),
        signal_ranges=ranges,
    )


@dataclass
class Recovery:
    """Analysis D: one row per step."""

    labels: list[str]
    settle_us: dict[str, list[float]]  # per node, per step
    final_error_mv: dict[str, list[float]]  # end of each hold minus the model
    t: FloatArray
    traces: dict[str, FloatArray]  # V from ref


def holds(s: Slice) -> tuple[list[str], FloatArray]:
    """Input vectors for D: lowest-h flower, highest, lowest, then across the kink.

    The kink steps start from the flower whose z is nearest 0 and move its input with
    the largest |w| until z = -+KINK_STEP_V.
    """
    lo, hi = int(np.argmin(s.nodes.h[:, s.hidden])), int(np.argmax(s.nodes.h[:, s.hidden]))
    near = int(np.argmin(np.abs(s.nodes.z[:, s.hidden])))
    model = weights_file.load(paths.WEIGHTS_JSON)
    w = model.network.w1[s.hidden]
    i = int(np.argmax(np.abs(w)))

    def at_z(target: float) -> FloatArray:
        x: FloatArray = s.x[near].copy()
        x[i] += (target - s.nodes.z[near, s.hidden]) / w[i]
        return x

    k_lo, k_hi = at_z(-KINK_STEP_V), at_z(KINK_STEP_V)
    labels = [f"flower {lo}", f"flower {hi}", f"flower {lo}", "kink -20", "kink +20", "kink -20"]
    return labels, np.array([s.x[lo], s.x[hi], s.x[lo], k_lo, k_hi, k_lo])


def recovery(found: ltspice.Setup, folder: Path, s: Slice) -> Recovery:
    """Steps between the holds, each held HOLD_S, settled to 0.1 mV."""
    labels, xs = holds(s)
    times = [0.0]
    for k in range(1, len(xs)):
        times += [k * HOLD_S, k * HOLD_S + RISE_S]
    times.append(len(xs) * HOLD_S)
    exprs = []
    for i, row in enumerate(network.INPUT_NAMES):
        vals = [xs[0, i]] + [x for k in range(1, len(xs)) for x in (xs[k - 1, i], xs[k, i])]
        vals.append(xs[-1, i])
        name = f"step_{row}"
        exprs.append((name, pwl(times, vals)))
    net = l1_netlist(
        s.positions, (HIDDEN,), s.inverters, [f"V({n})" for n, _ in exprs], f"L1 {HIDDEN} steps"
    )
    for name, value in exprs:
        net.voltage(name, name, value)
    net.directives.append(f".tran 0 {len(xs) * HOLD_S:g} 0 0.5u")
    tr = ltspice.run(found, net.text(), folder, f"steps_{HIDDEN}")[0]
    model = circuit.simulate(s.positions, circuit.ideal_params(s.positions), xs)
    expect = {HIDDEN: model.h[:, s.hidden]}
    for inv in s.inverters:
        expect[inv] = model.xbar[:, pos.L1_INVERTERS.index(inv)]
    t = tr["time"]
    settle: dict[str, list[float]] = {n: [] for n in expect}
    final: dict[str, list[float]] = {n: [] for n in expect}
    for n, want in expect.items():
        trace = v(tr, n)
        for k in range(len(xs)):
            t0, t1 = k * HOLD_S, (k + 1) * HOLD_S
            end = s4_analysis.time_mean(t, trace, t1 - 0.5e-3, t1)
            final[n].append((end - want[k]) * 1e3)
            if k:
                tol = s4_analysis.SETTLE_TOL_MV * 1e-3
                settle[n].append(s4_analysis.settle_time(t, trace, t0, t1, tol, end) * 1e6)
    traces = {n: v(tr, n) for n in expect} | {"out": v(tr, out_node(f"L1.{HIDDEN}"))}
    return Recovery(labels, settle, final, t, traces)


@dataclass
class Inverter:
    """Analysis F."""

    name: str
    load_ohms: float  # the row's weights in parallel (Rb not included)
    gain: float
    gain_error_ppm: float
    offset_uv: float
    out_range_abs: tuple[float, float]
    x: FloatArray
    out: FloatArray


def heaviest_row(positions: tuple[pos.Position, ...]) -> tuple[str, float]:
    """The L1 inverted row with the most weight conductance on it, and that load (ohms)."""
    loads = {
        inv: sum(
            1 / p.ideal_ohms for p in positions if p.source == inv and p.role == pos.Role.WEIGHT
        )
        for inv in pos.L1_INVERTERS
    }
    name = max(loads, key=lambda k: loads[k])
    return name, 1 / loads[name]


def inverter(found: ltspice.Setup, folder: Path, s: Slice) -> Inverter:
    """DC sweep of the heaviest-loaded inverter's input over +-1 V."""
    name, load = heaviest_row(s.positions)
    row = name.removesuffix("bar")
    inputs = [f"V({SWEEP_NODE})" if r == row else "0" for r in network.INPUT_NAMES]
    net = l1_netlist(s.positions, (), (name,), inputs, f"L1 {name} inverter")
    net.voltage(SWEEP_NODE, SWEEP_NODE, "0")
    lim = INVERTER_SWEEP_V
    net.directives.append(f".dc V{SWEEP_NODE} {-lim:g} {lim:g} 0.01")
    tr = ltspice.run(found, net.text(), folder, f"inverter_{name}")[0]
    x, out = v(tr, row), v(tr, name)
    gain, offset = (float(c) for c in np.polyfit(x, out, 1))
    return Inverter(
        name,
        load,
        gain,
        (-gain - 1) * 1e6,
        offset * 1e6,
        (float(np.min(tr[f"V({name})"])), float(np.max(tr[f"V({name})"]))),
        x,
        out,
    )


@dataclass
class L1Results:
    """Everything S4 found on the L1 slice."""

    flowers: Flowers
    recovery: Recovery
    inverter: Inverter


def run_all(found: ltspice.Setup, folder: Path) -> L1Results:
    """Analyses D-F."""
    s = load_slice()
    return L1Results(
        flowers(found, folder, s), recovery(found, folder, s), inverter(found, folder, s)
    )
