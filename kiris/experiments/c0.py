"""C0: calibrate every ADS channel against ADS #3 (Q11, roadmap 3.6, DR-29).

Harness, by the firmware's ADC layout (VER):
- se3 (Q11): all 12 ADS inputs tied to one node driven by the spare DAC (mux ch 6,
  DR-11), nothing else on any ADS input. Channels are fitted onto ADS #3 A3.
- diff4 (DR-29 C0 redesign): the 12 signal inputs (A0-A2 of all four chips) on the
  spare DAC; all four A3 inputs on the ref node (the BENCH ref buffer on D until
  L1's exists). The differential channels are fitted onto ADS #3 A0-A3 and the
  single-ended refs onto ADS #3 A3 (offset only). The DAC levels 1.0-4.0 V put
  -1.5 to +1.5 V across the differential inputs.

One run, in this order:

1. 9 levels from 1.0 to 4.0 V, up and then back down (owner, 2026-12-11: 18
   points, a drift and hysteresis check). At each point a SETTLE_ROUNDS settle
   take (recorded, never fitted: E0 saw round 1 read high after a step), then
   the ROUNDS-round take the fit uses.
2. A HOLD_ROUNDS hold at code 2048 with MEAS, then the same with JIG. The two
   round periods pin down the frequency of the tone on the DAC output (a
   diagnostic; E1a found one near 92 Hz).

Each take sends its setting and measurement back to back (DR-16). The run folder
gets plan.json so the analysis knows which take is which. The calibration file is
written separately, on purpose, by `c0 fit` (kiris.experiments.c0_report).

    KIRIS_PORT=/dev/cu.usbmodem11301 .venv/bin/python -m kiris.experiments.c0 run \\
        --power "laptop battery"
    .venv/bin/python -m kiris.experiments.c0 fit data/raw/C0_<...>
    .venv/bin/python -m kiris.experiments.c0 compare data/raw/C0_<...>
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from kiris import channels, config, paths, runs
from kiris.capture import FAKE_RUNS_DIR, csv_text
from kiris.clock import local_now
from kiris.fake_firmware import FakeBench
from kiris.instrument import Instrument, InstrumentError, Measurement, open_instrument

# 1.0, 1.375, ... 4.0 V on the spare DAC, from its E1a fit (E1a_2026-12-11T15-54:
# VCC 4.9676 V, offset +3.5 mV). Exact volts don't matter: the fit is against A3.
LEVEL_CODES = (822, 1131, 1440, 1749, 2058, 2368, 2677, 2986, 3295)
SETTLE_ROUNDS = 5
ROUNDS = 850  # owner, 2026-12-17: 2x hold-derived mean-noise margin under 0.25 mV
HOLD_CODE = 2048
HOLD_ROUNDS = 200
EXPERIMENT = "C0"
HARNESS = {
    "se3": "all 12 ADS inputs on the spare DAC (ch 6)",
    "diff4": "A0-A2 of all four ADS on the spare DAC (ch 6); all four A3 on the ref node",
}


@dataclass(frozen=True)
class Plan:
    """What a C0 run does; saved as plan.json."""

    levels: tuple[int, ...] = LEVEL_CODES
    settle_rounds: int = SETTLE_ROUNDS
    rounds: int = ROUNDS
    hold_code: int = HOLD_CODE
    hold_rounds: int = HOLD_ROUNDS

    @property
    def sequence(self) -> tuple[int, ...]:
        """The levels up, then down: one fitted take per entry."""
        return self.levels + self.levels[::-1]

    @property
    def hold_take(self) -> int:
        """meas.csv: a settle and a fitted take per point, then the hold (1-based)."""
        return 2 * len(self.sequence) + 1

    def to_json(self, layout: channels.Layout = channels.SE3) -> str:
        """plan.json text."""
        doc = {
            **asdict(self),
            "sequence": list(self.sequence),
            "meas_takes": "settle, fit for each point in sequence; then the MEAS hold",
            "jig_takes": "the JIG hold",
            "harness": HARNESS[layout.name],
        }
        return json.dumps(doc, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        """Read plan.json back."""
        doc = json.loads(text)
        return cls(
            levels=tuple(int(c) for c in doc["levels"]),
            settle_rounds=int(doc["settle_rounds"]),
            rounds=int(doc["rounds"]),
            hold_code=int(doc["hold_code"]),
            hold_rounds=int(doc["hold_rounds"]),
        )


def acquire(
    instrument: Instrument, plan: Plan
) -> tuple[list[Measurement], list[Measurement], str | None]:
    """Run the plan; on a fault, return what was measured and the reason."""
    meas: list[Measurement] = []
    jig: list[Measurement] = []
    try:
        for code in plan.sequence:
            meas.append(instrument.meas_spare(plan.settle_rounds, code))
            meas.append(instrument.meas_spare(plan.rounds, code))
        meas.append(instrument.meas_spare(plan.hold_rounds, plan.hold_code))
        jig.append(instrument.jig(plan.hold_rounds, plan.hold_code))
    except InstrumentError as err:
        return meas, jig, f"stopped after {len(meas)} MEAS and {len(jig)} JIG takes: {err}"
    except KeyboardInterrupt:
        return meas, jig, f"stopped after {len(meas)} MEAS and {len(jig)} JIG takes: operator"
    return meas, jig, None


def run_files(
    instrument: Instrument, plan: Plan, meas: list[Measurement], jig: list[Measurement]
) -> dict[str, str]:
    """The run folder's files besides metadata.json; the layout follows the rounds' width."""
    layout = channels.WIDTHS[len(meas[0].rounds[0])] if meas else channels.SE3
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "plan.json": plan.to_json(layout),
    }
    if meas:
        files["meas.csv"] = csv_text(meas, layout)
    if jig:
        files["jig.csv"] = csv_text(jig)
    return files


def take_run(args: argparse.Namespace) -> int:
    """`c0 run`: take a C0 run; exit 1 if it stopped early (the partial run is still written)."""
    config.load_env()
    port = args.port or config.serial_port()
    if port and args.power is None:
        print("c0: --power is required on the real Uno", file=sys.stderr)
        return 2
    if port and args.boards is None:
        print("c0: --boards is required on the real Uno", file=sys.stderr)
        return 2
    when = local_now()
    plan = Plan()
    # The fake answers like the repo's firmware (DR-29); a real Uno says its layout in VER.
    fake = FakeBench(wiring="c0", adc="diff4", ripple=3e-4, ripple_hz=91.65)
    instrument = open_instrument(port, fake)
    try:
        version = instrument.version()
        meas, jig, stopped = acquire(instrument, plan)
    finally:
        instrument.close()
    meta = runs.build_metadata(
        experiment=EXPERIMENT,
        when=when,
        version=version,
        boards=args.boards or ["IO"],
        power=args.power if port else runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes=(args.notes + (f" [{stopped}]" if stopped else "")).strip(),
        fake=instrument.is_fake,
    )
    files = run_files(instrument, plan, meas, jig)
    folder = runs.write_run(args.out or (paths.RAW_DIR if port else FAKE_RUNS_DIR), meta, files)
    print(f"c0: wrote {folder}")
    if stopped:
        print(f"c0: {stopped}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """`c0 run` takes a run; `c0 fit RUN` writes the calibration file from a passing run;
    `c0 compare NEW` compares a run or file with the pinned one, writing no calibration."""
    parser = argparse.ArgumentParser(description="C0: ADC calibration against ADS #3 A3")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="take a C0 run (harness wired)")
    run.add_argument("--power", choices=runs.POWER, help="required on the real Uno")
    run.add_argument("--notes", default="")
    run.add_argument(
        "--boards", nargs="+", choices=runs.BOARDS, help="boards present (required on the real Uno)"
    )
    run.add_argument("--port", help="serial port (else KIRIS_PORT; neither: the fake)")
    run.add_argument("--out", type=Path, help="parent folder (default data/raw/)")
    fit = commands.add_parser("fit", help="write data/calibration/C0/<run_id>.json")
    fit.add_argument("run", type=Path, help="the C0 run folder")
    fit.add_argument("--dir", type=Path, help="calibration folder (default data/calibration/C0)")
    fit.add_argument(
        "--accept-pin-shift",
        action="store_true",
        help="owner only (DR-17 amendment): fit a run whose only failure is the pinned file",
    )
    fit.add_argument(
        "--accept-chip-shift",
        metavar="REASON",
        help="owner only (DR-17 second amendment): fit a run whose only failure is chip gain "
        "stability against the previous run or the pin; the reason is recorded",
    )
    cmp = commands.add_parser("compare", help="compare a C0 run or file with the pinned file")
    cmp.add_argument("new", type=Path, help="a C0 run folder or calibration file")
    cmp.add_argument("--against", type=Path, help="older run or file (default: bench.json's pin)")
    cmp.add_argument("--out", type=Path, help="results folder (default results/C0)")
    args = parser.parse_args(argv)
    if args.command == "run":
        return take_run(args)
    if args.command == "compare":
        from kiris.experiments import c0_compare  # analysis only when comparing

        return c0_compare.compare_command(args.new, args.against, args.out)
    from kiris.experiments import c0_report  # analysis only when fitting

    return c0_report.fit_command(args.run, args.dir, args.accept_pin_shift, args.accept_chip_shift)


if __name__ == "__main__":
    sys.exit(main())
