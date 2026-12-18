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

Each case also runs with near-ideal active parts (Avol 1e9, a 10 fA diode): that run
must agree to IDENTITY_LIMIT_MV, which shows the netlist and the model are the same
circuit, so the as-built gap is only the two effects the model leaves out. Case A then
runs with one of them at a time, which splits the gap into a budget (not gated).
"""

import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def model_nodes(positions: tuple[pos.Position, ...], values: Values, x: FloatArray) -> FloatArray:
    """The circuit model's nodes (flowers, nodes), V from ref, in `node_names` order."""
    nodes = circuit.simulate(positions, model_params(values), x)
    return np.column_stack([nodes.xbar, nodes.h, nodes.hbar, nodes.y])


def spice_nodes(traces: ltspice.Traces) -> tuple[FloatArray, FloatArray]:
    """SPICE's nodes (flowers, nodes), V from ref, and absolute ref per flower."""
    ref = traces[f"V({REF_NODE})"]
    cols = [traces[f"V({n})"] - ref for n in node_names()]
    return np.column_stack(cols), ref


AS_BUILT = "as built"
IDEAL = "ideal parts"


def runs(case_list: list[Case]) -> list[Run]:
    """Each case as built and with ideal parts (both gated), then case A's budget runs."""
    out = [Run(c, Parts(), AS_BUILT, LIMIT_MV) for c in case_list]
    out += [Run(c, Parts(True, True), IDEAL, IDENTITY_LIMIT_MV) for c in case_list]
    first = case_list[0]
    out.append(Run(first, Parts(ideal_diode=True), "open-loop gain only", None))
    out.append(Run(first, Parts(ideal_opamp=True), "diode leakage only", None))
    return out


def compare(run: Run, sim: FloatArray, ref: FloatArray, model: FloatArray) -> CaseResult:
    """Max |SPICE - model| per node and over the run, against the run's limit."""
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
    model = model_nodes(positions, case.values, x)
    return compare(run, sim, ref, model), sim, model


Outcome = tuple[CaseResult, FloatArray, FloatArray]


def write_deviations(results: list[Outcome], path: Path) -> None:
    """Every flower and node of the as-built runs (the gated, physical ones)."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "flower", "node", "spice_v", "model_v", "dev_mv"])
        for result, sim, model in results:
            if result.parts != AS_BUILT:
                continue
            for i in range(sim.shape[0]):
                for j, name in enumerate(node_names()):
                    dev = (sim[i, j] - model[i, j]) * 1e3
                    row = [result.name, i + 1, name, f"{sim[i, j]:.9f}", f"{model[i, j]:.9f}"]
                    writer.writerow([*row, f"{dev:+.6f}"])


def plot(results: list[CaseResult], path: Path) -> None:
    """Max |SPICE - model| per node: as-built cases, and case A's budget."""
    names = node_names()
    as_built = [r for r in results if r.parts == AS_BUILT]
    budget = [r for r in results if r.name == as_built[0].name and r.parts != IDEAL]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for ax, group, title in (
        (axes[0], as_built, "as built (MCP6002 level2, 1N4148), per case"),
        (axes[1], budget, f"case {as_built[0].name}: one effect at a time"),
    ):
        width = 0.8 / len(group)
        for k, r in enumerate(group):
            xs = np.arange(len(names)) + (k - (len(group) - 1) / 2) * width
            label = f"case {r.name}" if group is as_built else r.parts
            ax.bar(xs, [max(r.max_dev_mv[n], 1e-6) * 1e3 for n in names], width, label=label)
        ax.axhline(LIMIT_MV * 1e3, color="black", linewidth=0.8, linestyle="--", label="limit")
        ax.set_yscale("log")
        ax.set_ylabel("max |SPICE - model| (µV)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper left", ncols=4)
    axes[1].set_xticks(np.arange(len(names)), names)
    fig.suptitle("S5: full netlist against the circuit model, 150 flowers")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(results: list[Outcome], out: Path = RESULTS_S5) -> None:
    """summary.json, deviations.csv and s5.png."""
    out.mkdir(parents=True, exist_ok=True)
    plain = [r for r, _, _ in results]
    summary = {
        "limit_mv": LIMIT_MV,
        "identity_limit_mv": IDENTITY_LIMIT_MV,
        "passed": all(r.ok for r in plain),
        "runs": [asdict(r) for r in plain],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_deviations(results, out / "deviations.csv")
    plot(plain, out / "s5.png")


def report(results: list[CaseResult]) -> str:
    """The console report, one block per run."""
    lines = [f"S5: full netlist vs circuit model, 150 flowers (limit {LIMIT_MV} mV)"]
    for r in results:
        verdict = "budget" if r.limit_mv is None else ("ok" if r.ok else "NOT ok")
        lines.append(
            f"  case {r.name}, {r.parts}: worst {r.worst_mv * 1e3:.2f} µV on {r.worst_node} "
            f"(flower {r.worst_flower}); ref {r.ref_dev_mv * 1e3:.2f} µV; {verdict}"
        )
        groups = [
            f"{label} {max(r.max_dev_mv[n] for n in names) * 1e3:.2f}" for label, names in GROUPS
        ]
        lines.append("    max per group (µV): " + ", ".join(groups))
    return "\n".join(lines)


def main() -> int:
    """Run S5 and write results/S5; exit 2 if LTspice is not set up, 1 if the gate fails."""
    config.load_env()
    try:
        found = ltspice.setup()
    except ltspice.LtspiceError as exc:
        print(f"sim: {exc}", file=sys.stderr)
        return 2
    positions, x = flowers()
    rows = placement.read(paths.PLACEMENT_CSV)
    results = [run_case(found, r, positions, x) for r in runs(cases(rows, divider_pair()))]
    write_results(results)
    print(report([r for r, _, _ in results]))
    return 0 if all(r.ok for r, _, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
