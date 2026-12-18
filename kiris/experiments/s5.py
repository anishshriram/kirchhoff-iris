"""S5: the whole network in LTspice against the circuit model, all 150 flowers (Q14 S5).

Roadmap 1.6: a netlist generated from `weights.json` and `placement.csv`, the DC
operating point for every flower, within about 0.1 mV of the S2 model at every node.
Gaps become model additions. The op-amp is `level2` at the MCP6002 datasheet figures
and the diode LTspice's 1N4148 (DR-19). Three cases, each gated:

- A, nominal: M2 values, Vos = 0, nominal divider.
- B, offsets: as A, with a fixed seeded Vos, U(+-4.5 mV), on the 15 halves and the ref
  follower, which exercises DR-12's h_off on the flowers whose neurons are off.
- C, measured: placement's measured values where it has them (the sorted pack), nominal
  elsewhere, and the measured DIV pair from the pack bags, so ref moves.

The model gets exactly the case's values (`kiris.netlist.model_params`); every signal
node (x-bar, h, h-bar, y, V from ref) and ref itself are compared.

Each run's model gets the same open-loop gain and diode reverse current as its netlist
(DR-28). Each case also runs with near-ideal active parts (Avol 1e9, a 10 fA diode):
that run must agree to IDENTITY_LIMIT_MV, which shows the netlist and the model are the
same circuit. Case A also runs with one effect at a time. Every run also reports its
gap to the model without the DR-28 terms (`without_terms_mv`, not gated).
"""

import math
import sys
from dataclasses import dataclass, replace

import numpy as np

from kiris import circuit, config, data, ltspice, network, paths, placement, weights_file
from kiris import positions as pos
from kiris.convert import FloatArray
from kiris.experiments import pack, pack_bags
from kiris.experiments.s4_cases import step_table
from kiris.netlist import Parts, Values, full_netlist, model_params
from kiris.spice import REF_NODE

LIMIT_MV = 0.1  # roadmap 1.6
IDENTITY_LIMIT_MV = 0.001  # near-ideal parts: what is left is solver precision
MIN_AOL = 10 ** (88 / 20)  # MCP6002 datasheet minimum A_OL, 88 dB (DS20001733L; typical 112)
MAX_LEAK = 25e-9  # 1N4148 maximum reverse current at 20 V, 25 C (ours see 0.5-2 V)
VOS_LIMIT_V = 4.5e-3  # MCP6002 datasheet maximum (DR-12 used the same range)
VOS_SEED = 6  # case B's offsets are fixed so the netlist is reproducible
NETLIST_DIR = paths.REPO_ROOT / "hardware" / "ltspice" / "s5"
RESULTS_S5 = paths.RESULTS_DIR / "S5"
GROUPS = (
    ("xbar", pos.L1_INVERTERS),
    ("h", network.HIDDEN_NAMES),
    ("hbar", pos.L2_INVERTERS),
    ("y", network.OUTPUT_NAMES),
)


@dataclass(frozen=True)
class Case:
    """One S5 case: its name, what it tests, and its part values."""

    name: str
    about: str
    values: Values


@dataclass(frozen=True)
class Run:
    """One LTspice run: a case, how its active parts are modelled, and its limit (None: budget)."""

    case: Case
    parts: Parts
    label: str
    limit_mv: float | None

    @property
    def name(self) -> str:
        """A file-safe name, e.g. "a_as_built"."""
        return f"{self.case.name}_{self.label}".lower().replace(" ", "_").replace("-", "_")


@dataclass(frozen=True)
class CaseResult:
    """SPICE against the model for one run (mV)."""

    name: str
    about: str
    parts: str
    limit_mv: float | None
    max_dev_mv: dict[str, float]  # per node
    worst_node: str
    worst_flower: int  # 1-based
    worst_mv: float
    ref_dev_mv: float  # absolute ref, SPICE minus the model's v_ref
    ok: bool
    without_terms_mv: float  # worst |SPICE - model| with the DR-28 terms off


def flowers() -> tuple[tuple[pos.Position, ...], FloatArray]:
    """The positions from weights.json and the 150 flowers scaled as in training (Q3)."""
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    return positions, data.scale(data.load().features, model.scaling)


def divider_pair() -> tuple[float, float]:
    """The DIV bag's two parts in ohms (ratio x the nominal GOLD), top first (Q7, 4.3)."""
    folders, _ = pack.complete_folders(sorted(paths.RAW_DIR.glob("Pack_*")))
    selection = pack_bags.selection_for(pack.load_readings(folders, pack.load_remeasure()))
    top, bot = (a.reading.ratio * pack.GOLD_NOMINAL_OHMS for a in selection.assignments[:2])
    return top, bot


def cases(rows: list[placement.Row], divider: tuple[float, float]) -> list[Case]:
    """Cases A-C from placement.csv and the measured divider."""
    nominal = placement.nominal_ohms(rows)
    measured = {r.position_id: float(r.measured_ohms) for r in rows if r.measured_ohms}
    zero = dict.fromkeys(pos.OPAMPS, 0.0)
    rng = np.random.default_rng(VOS_SEED)
    offsets = rng.uniform(-VOS_LIMIT_V, VOS_LIMIT_V, len(pos.OPAMPS) + 1)
    return [
        Case("A", "nominal parts (M2), Vos 0, nominal divider", Values(nominal, zero)),
        Case(
            "B",
            f"nominal parts, seeded Vos U(+-4.5 mV) (seed {VOS_SEED}), ref follower included",
            Values(
                nominal,
                dict(zip(pos.OPAMPS, (float(v) for v in offsets[:-1]), strict=True)),
                ref_vos=float(offsets[-1]),
            ),
        ),
        Case(
            "C",
            f"measured where placement has them ({len(measured)} parts), measured DIV pair",
            Values(nominal | measured, zero, div_top=divider[0], div_bot=divider[1]),
        ),
    ]


def node_names() -> list[str]:
    """Every compared signal node, in Q10 order of groups."""
    return [n for _, names in GROUPS for n in names]


def model_nodes(
    positions: tuple[pos.Position, ...], values: Values, x: FloatArray, parts: Parts | None = None
) -> FloatArray:
    """The circuit model's nodes (flowers, nodes), V from ref, in `node_names` order."""
    nodes = circuit.simulate(positions, model_params(values, parts), x)
    return np.column_stack([nodes.xbar, nodes.h, nodes.hbar, nodes.y])


def spice_nodes(traces: ltspice.Traces) -> tuple[FloatArray, FloatArray]:
    """SPICE's nodes (flowers, nodes), V from ref, and absolute ref per flower."""
    ref = traces[f"V({REF_NODE})"]
    cols = [traces[f"V({n})"] - ref for n in node_names()]
    return np.column_stack(cols), ref


AS_BUILT = "as built"
IDEAL = "ideal parts"


def runs(case_list: list[Case]) -> list[Run]:
    """Each case as built and with ideal parts, then case A with one effect at a time."""
    out = [Run(c, Parts(), AS_BUILT, LIMIT_MV) for c in case_list]
    out += [Run(c, Parts(True, True), IDEAL, IDENTITY_LIMIT_MV) for c in case_list]
    first = case_list[0]
    out.append(Run(first, Parts(ideal_diode=True), "open-loop gain only", LIMIT_MV))
    out.append(Run(first, Parts(ideal_opamp=True), "diode leakage only", LIMIT_MV))
    # Reported, not gated: D2's drop is a constant 0.6 V in the model, and the (-) nodes an
    # off h ends on are taken at Vos; both errors scale as 1/A (DR-28).
    out.append(Run(first, Parts(avol=MIN_AOL), "open-loop gain 88 dB", None))
    return out


def compare(
    run: Run, sim: FloatArray, ref: FloatArray, model: FloatArray, plain: FloatArray | None = None
) -> CaseResult:
    """Max |SPICE - model| per node and over the run, against the run's limit.

    `plain` is the model without the DR-28 terms (defaults to `model`).
    """
    plain = model if plain is None else plain
    dev = np.abs(sim - model) * 1e3
    names = node_names()
    flower, column = np.unravel_index(int(np.argmax(dev)), dev.shape)
    ref_dev = float(np.max(np.abs(ref - run.case.values.v_ref)) * 1e3)
    worst = float(dev[flower, column])
    limit = run.limit_mv
    return CaseResult(
        run.case.name,
        run.case.about,
        run.label,
        limit,
        {n: float(v) for n, v in zip(names, dev.max(axis=0), strict=True)},
        names[int(column)],
        int(flower) + 1,
        worst,
        ref_dev,
        limit is None or (worst <= limit and ref_dev <= limit),
        float(np.max(np.abs(sim - plain)) * 1e3),
    )


def run_case(
    found: ltspice.Setup, run: Run, positions: tuple[pos.Position, ...], x: FloatArray
) -> tuple[CaseResult, FloatArray, FloatArray]:
    """Simulate one run over the flowers; returns the result, SPICE and model nodes."""
    case = run.case
    inputs = [step_table(x[:, i]) for i in range(network.N_INPUTS)]
    title = f"S5 case {case.name}, {run.label}: {case.about}"
    net = full_netlist(positions, case.values, inputs, title, run.parts)
    net.directives += [".param n=1", f".step param n 1 {len(x)} 1", ".op"]
    traces = ltspice.run(found, net.text(), NETLIST_DIR, run.name)[0]
    sim, ref = spice_nodes(traces)
    model = model_nodes(positions, case.values, x, run.parts)
    plain = model_nodes(positions, case.values, x)
    return compare(run, sim, ref, model, plain), sim, model


Outcome = tuple[CaseResult, FloatArray, FloatArray]


def worst_cases(
    positions: tuple[pos.Position, ...], values: Values, x: FloatArray
) -> dict[str, dict[str, float]]:
    """Model only: how far each DR-28 term moves h and y (max over flowers, mV)."""
    base = model_params(values)
    plain = model_nodes(positions, values, x)
    terms = {
        "typical (112 dB, 2.52 nA)": (Parts().model_terms()),
        "gain 88 dB (datasheet minimum)": (MIN_AOL, 0.0),
        "leakage 25 nA (datasheet maximum at 20 V)": (math.inf, MAX_LEAK),
        "both worst": (MIN_AOL, MAX_LEAK),
    }
    out = {}
    for label, (aol, leak) in terms.items():
        params = replace(base, aol=aol, diode_leak=leak)
        nodes = circuit.simulate(positions, params, x)
        dev = np.column_stack([nodes.xbar, nodes.h, nodes.hbar, nodes.y]) - plain
        h, y = np.abs(dev[:, 4:8]).max(), np.abs(dev[:, 12:]).max()
        out[label] = {"h_mv": float(h) * 1e3, "y_mv": float(y) * 1e3}
    return out


def main() -> int:
    """Run S5 and write results/S5; exit 2 if LTspice is not set up, 1 if the gate fails."""
    from kiris.experiments.s5_report import report, write_results  # it imports this module

    config.load_env()
    try:
        found = ltspice.setup()
    except ltspice.LtspiceError as exc:
        print(f"sim: {exc}", file=sys.stderr)
        return 2
    positions, x = flowers()
    rows = placement.read(paths.PLACEMENT_CSV)
    case_list = cases(rows, divider_pair())
    results = [run_case(found, r, positions, x) for r in runs(case_list)]
    worst = worst_cases(positions, case_list[0].values, x)
    write_results(results, worst)
    print(report([r for r, _, _ in results]))
    print("DR-28 terms alone, case A, max shift (mV):")
    for label, shift in worst.items():
        print(f"  {label}: h {shift['h_mv']:.3f}, y {shift['y_mv']:.3f}")
    return 0 if all(r.ok for r, _, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
