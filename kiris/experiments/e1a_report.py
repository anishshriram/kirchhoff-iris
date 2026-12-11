"""E1a outputs: results/E1a/<run_id>/summary.json, the figure, and the console report.

.venv/bin/python -m kiris.experiments.e1a_report data/raw/E1a_<...>
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kiris import paths
from kiris.experiments.e1a_analysis import E1aResult, analyse, load

RESULTS_E1A = paths.RESULTS_DIR / "E1a"


def plot(result: E1aResult, path: Path) -> None:
    """Residuals in DAC steps against code for every DAC, and the hold noise per channel."""
    fig, (res_ax, noise_ax) = plt.subplots(2, 1, figsize=(8, 6.5))
    for i, dac in enumerate(result.dacs):
        codes = [p[0] for p in dac.points]
        steps = [p[2] for p in dac.points]
        res_ax.plot(codes, steps, ".-", markersize=3, linewidth=0.6, color=f"C{i}", label=dac.name)
    res_ax.axhline(0, color="black", linewidth=0.5)
    res_ax.set_xlabel("DAC code")
    res_ax.set_ylabel("residual (DAC steps)")
    res_ax.set_title(f"E1a {result.run_id}: residual from the fine-range line fit")
    res_ax.legend(fontsize=8, ncol=5)
    m = result.mains
    names = ["x1", "x2", "x3", "x4"]
    width = 0.25
    for k, (label, values) in enumerate(
        [
            ("single round", m.sd_mv),
            ("N=4", m.after_avg_mv["N=4"]),
            ("N=20", m.after_avg_mv["N=20"]),
        ]
    ):
        noise_ax.bar([j + k * width for j in range(4)], values, width, label=label)
    noise_ax.set_xticks([j + width for j in range(4)], names)
    noise_ax.set_ylabel("noise at code 2048 (mV RMS)")
    noise_ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(result: E1aResult, out: Path = RESULTS_E1A) -> Path:
    """summary.json and e1a.png, regenerated from the raw run (Q15)."""
    folder = out / result.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    plot(result, folder / "e1a.png")
    return folder


def report(result: E1aResult) -> str:
    """The console summary."""
    lines = [f"E1a {result.run_id} (raw ADS codes; C0 not applied)"]
    for d in result.dacs:
        lines.append(
            f"  {d.name:>5} (ch {d.mux_channel}): VCC {d.vcc_implied:.4f} V, "
            f"offset {d.intercept_mv:+.2f} mV, fine max {d.fine_max_steps:.2f} steps "
            f"(rms {d.fine_rms_steps:.2f}), coarse max {d.coarse_max_steps:.2f}, "
            f"code 0 reads {d.zero_code_mv:.2f} mV, first round {d.first_round_mv:+.2f} mV"
        )
    m = result.mains
    aliases = ", ".join(f"{k} -> {v:.3f}" for k, v in m.alias_cycles_per_round.items())
    lines.append(f"  mains check at 2048, {m.round_ms:.1f} ms per round ({aliases} cycles/round)")
    for i, name in enumerate(["x1", "x2", "x3", "x4"]):
        lines.append(
            f"    {name}: {m.sd_mv[i]:.2f} mV per round, peak at {m.peak_cycles_per_round[i]:.3f} "
            f"cycles/round; N=4 {m.after_avg_mv['N=4'][i]:.2f} mV "
            f"(white {m.white_expectation_mv['N=4'][i]:.2f}), "
            f"N=20 {m.after_avg_mv['N=20'][i]:.2f} mV "
            f"(white {m.white_expectation_mv['N=20'][i]:.2f})"
        )
    lines.extend(f"  warning: {w}" for w in result.warnings)
    return "\n".join(lines)


def run(folder: Path, out: Path = RESULTS_E1A) -> E1aResult:
    """Analyse one E1a run folder and write its results."""
    result = analyse(*load(folder))
    write_results(result, out)
    return result


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="E1a analysis")
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS_E1A)
    args = parser.parse_args(argv)
    result = run(args.run, args.out)
    print(report(result))
    print(f"e1a: wrote {args.out / result.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
