"""`make smoke`: the whole measurement pipeline end to end against the fake instrument.

AGENTS.md "Testing": set inputs, measure, convert, compare to the model, produce the
figure. All 150 flowers are set through the fake Uno (IO, L1 and L2 present, ideal
parts, bench-like noise and a 4.96 V supply), read back with MEAS in the DR-29
layout (4 chips, every node against ref on its own chip, with chip grounds a few mV
apart that the differential reads cancel), converted in `kiris.convert` and compared
with:

- M1 (Q14): the abstract network on the measured inputs;
- ideal parts with the measured ref and 5V = 2 x ref (as C3 infers it, Q11).

The gap between the two is the supply scaling of the bias lines, an explained error.
M2-M5 need placement.csv and calibration data and come with the analysis feature.
The run folder and figure go to a temporary folder, never data/raw/; the run is read
back through `kiris.rawdata` and must equal what was measured. Exit code 1
if any node's RMS error against the second model exceeds the Q1 5 mV.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import circuit, data, network, paths, rawdata, runs, weights_file
from kiris import positions as pos
from kiris.capture import csv_text
from kiris.channels import wire_to_node
from kiris.clock import local_now
from kiris.convert import FloatArray, network_units, ref_volts, volts_to_dac_codes
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument, Measurement

ROUNDS = 4  # Q10: start at N = 4
PASS_MV = 5.0  # Q1
NODE_NAMES = (*network.HIDDEN_NAMES, *network.OUTPUT_NAMES)
# DR-29: chip grounds apart by a few mV (C1 22-04 saw 2.7 mV on one input); mean 0 V.
CHIP_GROUND_VOLTS = (1.0e-3, -2.7e-3, 0.5e-3, 1.2e-3)


def rms_mv(measured: FloatArray, predicted: FloatArray) -> FloatArray:
    """RMS error per column, in mV."""
    return np.asarray(np.sqrt(np.mean((measured - predicted) ** 2, axis=0)) * 1e3)


def plot(levels: dict[str, FloatArray], path: Path) -> None:
    """Bar chart of RMS error per node for each model level, with the Q1 line."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.8 / len(levels)
    positions = np.arange(len(NODE_NAMES))
    for i, (label, values) in enumerate(levels.items()):
        ax.bar(positions + i * width, values, width, label=label)
    ax.axhline(PASS_MV, color="black", linewidth=0.8, linestyle="--", label="Q1: 5 mV")
    ax.set_xticks(positions + width * (len(levels) - 1) / 2, NODE_NAMES)
    ax.set_ylabel("RMS error (mV)")
    ax.set_title("Smoke test: fake instrument vs model, 150 flowers")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test; returns the exit code."""
    parser = argparse.ArgumentParser(description="End-to-end run against the fake instrument")
    parser.add_argument("--out", type=Path, help="output folder (default: a new temp folder)")
    args = parser.parse_args(argv)
    out = args.out or Path(tempfile.mkdtemp(prefix="kiris-smoke-"))

    model = weights_file.load(paths.WEIGHTS_JSON)
    iris = data.load()
    x = data.scale(iris.features, model.scaling)
    bench = FakeBench(
        boards=frozenset({"IO", "L1", "L2"}), adc="diff4", chip_ground_volts=CHIP_GROUND_VOLTS
    )
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    version = instrument.version()
    layout = version.layout
    takes: list[Measurement] = []
    for code_row in volts_to_dac_codes(x):
        c1, c2, c3, c4 = (int(c) for c in code_row)
        takes.append(instrument.meas(ROUNDS, (c1, c2, c3, c4)))
    instrument.close()

    mean_codes = np.array([np.mean(wire_to_node(t.rounds, layout), axis=0) for t in takes])
    nodes = network_units(mean_codes, layout)  # x1-x4, h1-h4, y1-y3 in network units
    x_meas, measured = nodes[:, :4], nodes[:, 4:]

    m1 = network.forward(model.network, x_meas)
    v_ref = float(np.mean(ref_volts(mean_codes, layout)))  # the chip grounds average out
    positions = pos.build(model.network, model.masks)
    params = circuit.CircuitParams(
        ohms={p.id: p.ideal_ohms for p in positions},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=v_ref,
        v_5v=2 * v_ref,
    )
    parts = circuit.simulate(positions, params, x_meas)
    levels = {
        "M1 network": rms_mv(measured, np.hstack([m1.h, m1.y])),
        "ideal parts, measured ref": rms_mv(measured, np.hstack([parts.h, parts.y])),
    }

    meta = runs.build_metadata(
        experiment="SMOKE",
        when=local_now(),
        version=version,
        boards=["IO", "L1", "L2"],
        power=runs.FAKE_POWER,
        n_avg=ROUNDS,
        notes="make smoke: fake instrument, 150 flowers",
        fake=True,
    )
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "meas.csv": csv_text(takes, layout),
    }
    folder = runs.write_run(out, meta, files)
    stored = rawdata.load_meas_run(folder, frozenset({layout.name}))
    if any(
        not np.array_equal(s, wire_to_node(t.rounds, layout))
        for s, t in zip(stored.takes, takes, strict=True)
    ):
        print("smoke: FAIL, the run folder does not read back as measured", file=sys.stderr)
        return 1
    figure = out / "smoke_rms.png"
    plot(levels, figure)

    accuracy = float(np.mean(network.predict(measured[:, 4:]) == iris.labels))
    software = network.accuracy(model.network, x, iris.labels)
    for label, values in levels.items():
        print(
            f"{label:>26}: "
            + " ".join(f"{n} {v:.2f}" for n, v in zip(NODE_NAMES, values, strict=True))
            + " mV RMS"
        )
    print(f"accuracy: fake hardware {accuracy:.3f}, software {software:.3f}")
    print(f"smoke: run {folder}\nsmoke: figure {figure}")
    worst = float(np.max(levels["ideal parts, measured ref"]))
    if worst > PASS_MV:
        print(f"smoke: FAIL, worst node {worst:.2f} mV > {PASS_MV} mV", file=sys.stderr)
        return 1
    print(f"smoke: pass, worst node {worst:.2f} mV RMS (Q1 limit {PASS_MV} mV)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
