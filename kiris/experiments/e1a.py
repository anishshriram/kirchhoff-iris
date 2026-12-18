"""E1a: sweep every DAC unloaded and read it back, plus a mains check at mid-scale.

Roadmap 3.5 and Q14 E1 (unloaded part), Q8, DR-11. Wiring: x1-x4 DAC outputs
(mux ch 0, 1, 4, 5) straight to ADS #1 A0-A3; the spare DAC (ch 6) is read on the
jig's top sense line (ADS #3 A0), so it carries the jig's ~20 kOhm load.

One run, in this order:
1. x1-x4 together, every sweep code, `MEAS` with ROUNDS rounds each.
2. A hold at code 2048 for HOLD_ROUNDS rounds: the mains check (E0 found 60/120 Hz
   pickup; owner, 2026-12-11: part of E1a, a diagnostic; E2 still sets N).
3. The spare DAC, every sweep code, `JIG` with ROUNDS rounds each.

Sweep (owner, 2026-12-11): coarse 0 to 3,300 in steps of 100 (GAIN_ONE clips above
about 3,380 at VCC 4.96 V), fine 1,240-2,890 (1.5-3.5 V) in steps of 50. Each point
sends its setting and measurement back to back (DR-16). The run folder gets
`plan.json` so the analysis knows which take is which.

    KIRIS_PORT=/dev/cu.usbmodem11301 .venv/bin/python -m kiris.experiments.e1a \\
        --power "laptop battery"
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from kiris import config, paths, runs
from kiris.capture import FAKE_RUNS_DIR, csv_text
from kiris.clock import local_now
from kiris.fake_firmware import FakeBench
from kiris.instrument import Instrument, InstrumentError, Measurement, open_instrument

COARSE = tuple(range(0, 3301, 100))
FINE = tuple(range(1240, 2891, 50))
ROUNDS = 20  # E0: mains pickup averages out over about 20 rounds
HOLD_CODE = 2048
HOLD_ROUNDS = 200
EXPERIMENT = "E1a"


def sweep_codes() -> tuple[int, ...]:
    """Coarse and fine codes together, ascending."""
    return tuple(sorted(set(COARSE) | set(FINE)))


@dataclass(frozen=True)
class Plan:
    """What an E1a run does; saved as plan.json so the analysis knows which take is which."""

    sweep: tuple[int, ...] = field(default_factory=sweep_codes)
    fine: tuple[int, ...] = FINE
    rounds: int = ROUNDS
    hold_code: int = HOLD_CODE
    hold_rounds: int = HOLD_ROUNDS

    @property
    def hold_take(self) -> int:
        """meas.csv holds the sweep takes, then the hold (1-based take number)."""
        return len(self.sweep) + 1

    def to_json(self) -> str:
        """plan.json text."""
        doc = {**asdict(self), "spare_read_on": "ADS #3 A0 (jig top sense, ~20 kOhm load)"}
        return json.dumps(doc, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        """Read plan.json back."""
        doc = json.loads(text)
        return cls(
            sweep=tuple(int(c) for c in doc["sweep"]),
            fine=tuple(int(c) for c in doc["fine"]),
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
        for code in plan.sweep:
            meas.append(instrument.meas(plan.rounds, (code, code, code, code)))
        hold = plan.hold_code
        meas.append(instrument.meas(plan.hold_rounds, (hold, hold, hold, hold)))
        for code in plan.sweep:
            jig.append(instrument.jig(plan.rounds, code))
    except InstrumentError as err:
        return meas, jig, f"stopped after {len(meas)} MEAS and {len(jig)} JIG takes: {err}"
    except KeyboardInterrupt:
        return meas, jig, f"stopped after {len(meas)} MEAS and {len(jig)} JIG takes: operator"
    return meas, jig, None


def run_files(
    instrument: Instrument, plan: Plan, meas: list[Measurement], jig: list[Measurement]
) -> dict[str, str]:
    """The run folder's files besides metadata.json."""
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "plan.json": plan.to_json(),
    }
    if meas:
        files["meas.csv"] = csv_text(meas)
    if jig:
        files["jig.csv"] = csv_text(jig)
    return files


def main(argv: list[str] | None = None) -> int:
    """Take an E1a run; exit 1 if it stopped early (the partial run is still written)."""
    parser = argparse.ArgumentParser(description="E1a: DAC sweep and mains check")
    parser.add_argument("--power", choices=runs.POWER, help="required on the real Uno")
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--boards", nargs="+", choices=runs.BOARDS, help="boards present (required on the real Uno)"
    )
    parser.add_argument("--port", help="serial port (else KIRIS_PORT; neither: the fake)")
    parser.add_argument("--out", type=Path, help="parent folder (default data/raw/)")
    args = parser.parse_args(argv)
    config.load_env()
    port = args.port or config.serial_port()
    if port and args.power is None:
        print("e1a: --power is required on the real Uno", file=sys.stderr)
        return 2
    if port and args.boards is None:
        print("e1a: --boards is required on the real Uno", file=sys.stderr)
        return 2
    when = local_now()
    steps = Plan()
    instrument = open_instrument(port, FakeBench(wiring="e1a", ripple=5e-4))
    try:
        version = instrument.version()
        if (refused := runs.se3_only(version, "e1a")) is not None:
            print(refused, file=sys.stderr)
            return 2
        meas, jig, stopped = acquire(instrument, steps)
    finally:
        instrument.close()
    meta = runs.build_metadata(
        experiment=EXPERIMENT,
        when=when,
        version=version,
        boards=args.boards or ["IO", "JIG"],
        power=args.power if port else runs.FAKE_POWER,
        n_avg=ROUNDS,
        notes=(args.notes + (f" [{stopped}]" if stopped else "")).strip(),
        fake=instrument.is_fake,
    )
    files = run_files(instrument, steps, meas, jig)
    folder = runs.write_run(args.out or (paths.RAW_DIR if port else FAKE_RUNS_DIR), meta, files)
    print(f"e1a: wrote {folder}")
    if stopped:
        print(f"e1a: {stopped}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
