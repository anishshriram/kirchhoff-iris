"""S4 results (Q14, roadmap 1.5): runs every analysis, checks the gate, writes results/S4.

`make sim` runs this. Netlists are written to hardware/ltspice/s4 (the .cir files are
the committed LTspice sources; .raw and .log are regenerated and ignored). Without
LTSPICE_EXE and LTSPICE_LIB it stops with a message.
"""

import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kiris import config, ltspice, paths
from kiris.experiments import s4_analysis as sa
from kiris.experiments.s4_bench import BenchResults
from kiris.experiments.s4_bench import run_all as run_bench
from kiris.experiments.s4_l1 import HIDDEN, L1Results
from kiris.experiments.s4_l1 import run_all as run_l1

NETLIST_DIR = paths.REPO_ROOT / "hardware" / "ltspice" / "s4"
RESULTS_S4 = paths.RESULTS_DIR / "S4"


@dataclass(frozen=True)
class Check:
    """One gate criterion with its value and limit."""

    name: str
    value: float
    limit: float
    unit: str
    ok: bool


def gate(bench: BenchResults, l1: L1Results) -> list[Check]:
    """The S4 gate (owner-approved numbers; s4_analysis) from both cases."""
    kink = max([s.kink_dev_mv for s in bench.sweeps] + [l1.flowers.max_dev_mv])
    settle_us = max(x for vals in l1.recovery.settle_us.values() for x in vals)
    f = l1.flowers
    lo = min([r[0] for r in f.signal_ranges.values()] + [l1.inverter.out_range_abs[0]])
    hi = max([r[1] for r in f.signal_ranges.values()] + [l1.inverter.out_range_abs[1]])
    h_err = abs(f.top_h_minus_v_lin_mv)
    sig_lo, sig_hi = sa.SIGNAL_RANGE_V
    return [
        Check(
            "kink: max |h - model| in DC", kink, sa.KINK_LIMIT_MV, "mV", kink <= sa.KINK_LIMIT_MV
        ),
        Check(
            f"headroom: |h - V_lin| at the largest {HIDDEN}",
            h_err,
            sa.HEADROOM_H_LIMIT_MV,
            "mV",
            h_err <= sa.HEADROOM_H_LIMIT_MV,
        ),
        Check(
            "headroom: 5V minus the op-amp output",
            f.headroom_v,
            sa.HEADROOM_RAIL_V,
            "V (min)",
            f.headroom_v >= sa.HEADROOM_RAIL_V,
        ),
        Check(
            "recovery: slowest settle to 0.1 mV",
            settle_us * 1e-3,
            sa.SETTLE_LIMIT_S * 1e3,
            "ms",
            settle_us * 1e-6 <= sa.SETTLE_LIMIT_S,
        ),
        Check("signal nodes: lowest", lo, sig_lo, "V (min)", lo >= sig_lo),
        Check("signal nodes: highest", hi, sig_hi, "V", hi <= sig_hi),
    ]


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(header)
        out.writerows(rows)


def write_tables(bench: BenchResults, l1: L1Results, checks: list[Check], out: Path) -> None:
    """summary.json plus one CSV per analysis."""
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "gate": [asdict(c) for c in checks],
        "passed": all(c.ok for c in checks),
        "vos_trim": asdict(bench.trim),
        "bench_h_off_mv": bench.h_off_mv,
        "sweeps": [
            {
                "run_id": s.run_id,
                "swept": s.swept,
                "kink_dev_mv": s.kink_dev_mv,
                "slope_err_pct": s.slope_err_pct,
                "off_diff_mv": s.off_diff_mv,
                "out_off_v": s.out_off_v,
                "measured_out_off_v": s.measured_out_off_v,
                "meas_minus_sim_peak_mv": float(np.max(s.meas_minus_sim_mv)),
            }
            for s in bench.sweeps
        ],
        "flowers": {
            "max_dev_mv": l1.flowers.max_dev_mv,
            "top_flower": l1.flowers.top,
            "top_h_v": float(l1.flowers.model_h[l1.flowers.top]),
            "top_h_minus_v_lin_mv": l1.flowers.top_h_minus_v_lin_mv,
            "out_max_abs_v": l1.flowers.out_max_abs_v,
            "headroom_v": l1.flowers.headroom_v,
            "signal_ranges_abs_v": l1.flowers.signal_ranges,
        },
        "recovery": {
            "steps": l1.recovery.labels[1:],
            "settle_us": l1.recovery.settle_us,
            "final_error_mv": l1.recovery.final_error_mv,
        },
        "inverter": {k: val for k, val in asdict(l1.inverter).items() if k not in ("x", "out")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    _write_csv(
        out / "stability.csv",
        ["stray_pf", "hold_mv", "ripple_mv", "error_mv", "settle_us", "overshoot_mv"],
        [
            [st.pf, h, r, e, s, o]
            for st in bench.stability
            for h, r, e, s, o in zip(
                st.holds_mv, st.ripple_mv, st.error_mv, st.settle_us, st.overshoot_mv, strict=True
            )
        ],
    )
    _write_csv(
        out / "tones.csv",
        ["freq_hz", "amp_mv", "offset_mv", "excess_mv", "ideal_mv"],
        [
            [t.freq_hz, t.amp_mv, o, e, i]
            for t in bench.tones
            for o, e, i in zip(t.offsets_mv, t.excess_mv, t.ideal_mv, strict=True)
        ],
    )
    _write_csv(
        out / "sweep_points.csv",
        [
            "run_id",
            "v_lin_minus_h_off_mv",
            "meas_minus_model_mv",
            "meas_minus_sim_mv",
            "out_meas_minus_sim_mv",
        ],
        [
            [s.run_id, v * 1e3, a, b, o]
            for s in bench.sweeps
            for v, a, b, o in zip(
                s.points_v_lin,
                s.meas_minus_model_mv,
                s.meas_minus_sim_mv,
                s.out_meas_minus_sim_mv,
                strict=True,
            )
        ],
    )


def plot(bench: BenchResults, l1: L1Results, out: Path) -> None:
    """Figures: the knee against the simulation and tones, and the L1 step recovery."""
    fig, (top, mid, low) = plt.subplots(3, 1, figsize=(8, 11))
    for s in bench.sweeps:
        top.plot(s.points_v_lin * 1e3, s.meas_minus_sim_mv, ".", ms=3, label=f"{s.run_id} measured")
    for t in bench.tones:
        if t.freq_hz < 1000:
            top.plot(
                t.offsets_mv, t.excess_mv, "-", label=f"tone {t.amp_mv:g} mV, {t.freq_hz:g} Hz"
            )
    top.set_xlim(-150, 200)
    top.set_xlabel("model V_lin - h_off (mV)")
    top.set_ylabel("h minus simulated DC h (mV)")
    top.set_title("BENCH: the measured knee against the DC simulation and tone rectification")
    top.legend(fontsize=7)
    top.grid(alpha=0.3)
    for s in bench.sweeps:
        mid.plot(s.points_v_lin * 1e3, s.out_meas_minus_sim_mv, ".", ms=3, label=s.run_id)
    mid.set_xlim(-150, 200)
    mid.set_xlabel("model V_lin - h_off (mV)")
    mid.set_ylabel("op-amp output, measured - simulated (mV)")
    mid.set_title("BENCH: the op-amp output pin near the kink")
    mid.legend(fontsize=7)
    mid.grid(alpha=0.3)
    r = l1.recovery
    t_ms = r.t * 1e3
    for n, trace in r.traces.items():
        low.plot(t_ms, trace, label=n)
    low.set_xlabel("time (ms)")
    low.set_ylabel("V from ref")
    low.set_title(f"L1 {HIDDEN}: steps between flowers and across the kink")
    low.legend(fontsize=7)
    low.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "s4.png", dpi=130)
    plt.close(fig)


def report(bench: BenchResults, l1: L1Results, checks: list[Check]) -> str:
    """A short text summary for the console."""
    lines = ["S4 gate:"]
    lines += [
        f"  {'PASS' if c.ok else 'FAIL'}  {c.name}: {c.value:.4g} {c.unit} (limit {c.limit:g})"
        for c in checks
    ]
    t = bench.trim
    lines.append(f"Vos trim: target {t.target_mv:.3f} mV, check {t.check_mv:.3f} mV")
    for s in bench.sweeps:
        lines.append(
            f"{s.run_id} ({s.swept}): sim within {s.kink_dev_mv:.3f} mV of model; "
            f"measured minus sim peaks at {np.max(s.meas_minus_sim_mv):+.1f} mV; "
            f"out when off {s.out_off_v:+.3f} V "
            f"(measured {s.measured_out_off_v or float('nan'):+.3f})"
        )
    worst = max(max(st.ripple_mv) for st in bench.stability)
    pfs = ", ".join(f"{st.pf:g}" for st in bench.stability)
    lines.append(f"stability at the kink: largest ripple {worst:.3f} mV with {pfs} pF stray")
    return "\n".join(lines)


def main() -> int:
    """Run S4 and write results/S4; exit 2 if LTspice is not set up, 1 if the gate fails."""
    config.load_env()
    try:
        found = ltspice.setup()
    except ltspice.LtspiceError as exc:
        print(f"sim: {exc}", file=sys.stderr)
        return 2
    bench = run_bench(found, NETLIST_DIR)
    l1 = run_l1(found, NETLIST_DIR)
    checks = gate(bench, l1)
    write_tables(bench, l1, checks, RESULTS_S4)
    plot(bench, l1, RESULTS_S4)
    print(report(bench, l1, checks))
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
