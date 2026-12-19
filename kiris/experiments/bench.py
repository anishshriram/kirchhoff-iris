"""BENCH sweep: one input of the test neuron on board D, against the model (roadmap 5.2).

The neuron (roadmap 5.1, kiris.fake_neuron) has x1-x3 on its normal rows. One run
sweeps one input over CODES, up and then down, with the other three DACs at REST_CODE;
every other input is measured, not assumed (Q8). In order:

1. A HOLD_ROUNDS hold with every DAC at REST_CODE (noise and supply check only).
2. For each code: a SETTLE_ROUNDS take (recorded, never fitted: E0 saw round 1 read
   high after a step), then the ROUNDS-round take the analysis uses.

Each take sends its setting and its measurement back to back (DR-16). plan.json
records the plan, the firmware's ADC layout and which ADS channel reads which node,
so the analysis (kiris.experiments.bench_analysis) never guesses the wiring:
- se3 (roadmap 5.2): `CHANNELS`, Q10 channel indices, as every earlier run stored them;
- diff4 (DR-29): `DIFF4_NODES`, column names. DIV moves to ADS #4 A2 (spare; owner,
  2026-12-17) and the op-amp output to ADS #2 A1, which DIV frees, because ADS #2 A3
  becomes ref. h stays on ADS #2 A0.

    KIRIS_PORT=/dev/cu.usbmodem1301 .venv/bin/python -m kiris.experiments.bench run \\
        --input x1 --power "laptop battery"
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from kiris import channels, config, paths, protocol, runs
from kiris.capture import FAKE_RUNS_DIR, csv_text
from kiris.clock import local_now
from kiris.fake_firmware import FakeBench
from kiris.instrument import Instrument, InstrumentError, Measurement, open_instrument

EXPERIMENT = "BENCH"
INPUTS = ("x1", "x2", "x3")  # the rows wired to the neuron (notebook 2026-12-11 16:58)
REST_CODE = protocol.DAC_MID
# Q10 channel indices (0-11) of each node on the bench, roadmap 5.2 wiring: x1-x3
# read back at D's rows on ADS #1 A0-A2, h on ADS #2 A0, the ref divider on A1, the
# op-amp output (pin 7) on A3, ref on ADS #3 A3.
CHANNELS = {"x1": 0, "x2": 1, "x3": 2, "h": 4, "div": 5, "out": 7, "ref": 11}
# The same wiring as column names, per layout: which column holds each bench node.
SE3_NODES = {"x1": "x1", "x2": "x2", "x3": "x3", "h": "h1", "div": "h2", "out": "h4"}
DIFF4_NODES = {"x1": "x1", "x2": "x2", "x3": "x3", "h": "h1", "out": "h2", "div": "spare"}
NODE_COLUMNS = {"se3": SE3_NODES, "diff4": DIFF4_NODES}
COARSE = (1240, 2890, 50)  # about 1.5-3.5 V: h from about +1 V down to off
FINE = (1950, 2100, 5)  # around the kink (code ~2010 for x1 with x2, x3 at rest)
SETTLE_ROUNDS = 5
ROUNDS = 20  # owner, plan 2026-12-12: 20 rounds average the 91.65 Hz tone well enough
HOLD_ROUNDS = 200


def _span(start: int, stop: int, step: int) -> set[int]:
    return set(range(start, stop + 1, step))


@dataclass(frozen=True)
class Plan:
    """What a BENCH sweep does; saved as plan.json."""

    swept: str
    coarse: tuple[int, int, int] = COARSE
    fine: tuple[int, int, int] = FINE
    settle_rounds: int = SETTLE_ROUNDS
    rounds: int = ROUNDS
    hold_rounds: int = HOLD_ROUNDS
    rest_code: int = REST_CODE
    adc: str = "se3"  # the firmware's ADC layout (DR-29)

    def __post_init__(self) -> None:
        if self.swept not in INPUTS:
            raise ValueError(f"swept input must be one of {INPUTS}")
        if self.adc not in NODE_COLUMNS:
            raise ValueError(f"adc must be one of {sorted(NODE_COLUMNS)}")

    @property
    def nodes(self) -> dict[str, str]:
        """The column (node-order name) of each bench node in this layout."""
        return NODE_COLUMNS[self.adc]

    @property
    def codes(self) -> tuple[int, ...]:
        """Every swept code once, ascending."""
        return tuple(sorted(_span(*self.coarse) | _span(*self.fine)))

    @property
    def sequence(self) -> tuple[int, ...]:
        """The codes up, then down: one fitted take per entry."""
        return self.codes + self.codes[::-1]

    def setting(self, code: int) -> tuple[int, int, int, int]:
        """x1-x4 DAC codes with the swept input at `code` and the rest at rest_code."""
        index = INPUTS.index(self.swept)
        codes = [self.rest_code] * 4
        codes[index] = code
        return codes[0], codes[1], codes[2], codes[3]

    @staticmethod
    def fitted_take(point: int) -> int:
        """meas.csv take (1-based) of sequence entry `point` (0-based): hold, then pairs."""
        return 3 + 2 * point

    def to_json(self) -> str:
        """plan.json text."""
        doc: dict[str, object] = {
            **asdict(self),
            "sequence": list(self.sequence),
            "channels": CHANNELS if self.adc == "se3" else DIFF4_NODES,
            "meas_takes": "the hold; then settle, fit for each point in sequence",
        }
        if self.adc == "se3":
            del doc["adc"]  # se3 plan.json files stay as every earlier run wrote them
        return json.dumps(doc, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        """Read plan.json back; refuse a channel map other than this script's."""
        doc = json.loads(text)
        adc = str(doc.get("adc", "se3"))
        expected: object = CHANNELS if adc == "se3" else NODE_COLUMNS.get(adc)
        if doc.get("channels") != expected:
            raise ValueError(f"plan.json channels {doc.get('channels')} are not {expected}")

        def triple(key: str) -> tuple[int, int, int]:
            a, b, c = (int(v) for v in doc[key])
            return a, b, c

        return cls(
            swept=str(doc["swept"]),
            coarse=triple("coarse"),
            fine=triple("fine"),
            settle_rounds=int(doc["settle_rounds"]),
            rounds=int(doc["rounds"]),
            hold_rounds=int(doc["hold_rounds"]),
            rest_code=int(doc["rest_code"]),
            adc=adc,
        )


def acquire(instrument: Instrument, plan: Plan) -> tuple[list[Measurement], str | None]:
    """Run the plan; on a fault, return what was measured and the reason."""
    takes: list[Measurement] = []
    try:
        takes.append(instrument.meas(plan.hold_rounds, plan.setting(plan.rest_code)))
        for code in plan.sequence:
            takes.append(instrument.meas(plan.settle_rounds, plan.setting(code)))
            takes.append(instrument.meas(plan.rounds, plan.setting(code)))
    except InstrumentError as err:
        return takes, f"stopped after {len(takes)} MEAS takes: {err}"
    except KeyboardInterrupt:
        return takes, f"stopped after {len(takes)} MEAS takes: operator"
    return takes, None


def run_files(instrument: Instrument, plan: Plan, takes: list[Measurement]) -> dict[str, str]:
    """The run folder's files besides metadata.json."""
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "plan.json": plan.to_json(),
    }
    if takes:
        files["meas.csv"] = csv_text(takes, channels.layout(plan.adc))
    return files


def take_run(args: argparse.Namespace) -> int:
    """`bench run`: take a sweep; exit 1 if it stopped early (the partial run is still written)."""
    config.load_env()
    port = args.port or config.serial_port()
    if port and args.power is None:
        print("bench: --power is required on the real Uno", file=sys.stderr)
        return 2
    when = local_now()
    # The fake answers like the repo's firmware (DR-29); a real Uno says its layout in VER.
    fake = FakeBench(
        boards=frozenset(args.boards), wiring="bench", adc="diff4", ripple=3e-4, ripple_hz=91.65
    )
    instrument = open_instrument(port, fake)
    try:
        version = instrument.version()
        plan = Plan(swept=args.input, adc=version.layout.name)
        takes, stopped = acquire(instrument, plan)
    finally:
        instrument.close()
    meta = runs.build_metadata(
        experiment=EXPERIMENT,
        when=when,
        version=version,
        boards=args.boards,
        power=args.power if port else runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes="; ".join(n for n in (f"sweep {plan.swept}", args.notes) if n)
        + (f" [{stopped}]" if stopped else ""),
        fake=instrument.is_fake,
    )
    files = run_files(instrument, plan, takes)
    folder = runs.write_run(args.out or (paths.RAW_DIR if port else FAKE_RUNS_DIR), meta, files)
    print(f"bench: wrote {folder}")
    if stopped:
        print(f"bench: {stopped}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """`bench run --input xk` takes a sweep; the analysis runs from `make results`."""
    parser = argparse.ArgumentParser(description="BENCH neuron sweep (roadmap 5.2)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="sweep one input of the BENCH neuron")
    run.add_argument("--input", choices=INPUTS, required=True, help="the input to sweep")
    run.add_argument("--power", choices=runs.POWER, help="required on the real Uno")
    run.add_argument("--notes", default="")
    run.add_argument(
        "--boards",
        nargs="+",
        choices=runs.BOARDS,
        default=["IO", "JIG", "BENCH"],
        help="boards present",
    )
    run.add_argument("--port", help="serial port (else KIRIS_PORT; neither: the fake)")
    run.add_argument("--out", type=Path, help="parent folder (default data/raw/)")
    args = parser.parse_args(argv)
    return take_run(args)


if __name__ == "__main__":
    sys.exit(main())
