"""Take an L1 sweep: C2 (input inverters, roadmap 6.5) or C4 (one neuron's ReLU, 6.8).

Plans are in kiris.experiments.l1_plan. Each command prints its plan first; `--show`
stops there, so a plan can be checked away from the bench. The fake answers from
the circuit model with the plan's probes wired (kiris.fake_bench); a real Uno must
run the diff4 firmware (DR-29), since C4's (-) lead needs the spare column (DR-32).

    .venv/bin/python -m kiris.experiments.l1_sweep c2 --xbar x1bar x2bar x3bar --show
    KIRIS_PORT=/dev/cu.usbmodem11301 .venv/bin/python -m kiris.experiments.l1_sweep \\
        c4 --neuron h2 --power "laptop battery"
"""

import argparse
import sys
from pathlib import Path

from kiris import channels, circuit, config, paths, placement, runs
from kiris import positions as pos
from kiris.capture import FAKE_RUNS_DIR, csv_text
from kiris.clock import local_now
from kiris.experiments import l1_model
from kiris.experiments.l1_c4 import off_from_v
from kiris.experiments.l1_plan import (
    DEFAULT_OUT_COLUMN,
    OUT_COLUMNS,
    Plan,
    c2_plan,
    c4_plan,
    choose,
)
from kiris.fake_firmware import FakeBench
from kiris.instrument import Instrument, InstrumentError, Measurement, open_instrument
from kiris.network import HIDDEN_NAMES, INPUT_NAMES


def acquire(instrument: Instrument, plan: Plan) -> tuple[list[Measurement], str | None]:
    """The hold, then a settle and a fitted take per point; on a fault, what was measured."""
    found: list[Measurement] = []
    try:
        found.append(instrument.meas(plan.hold_rounds, plan.rest))
        for name, code in plan.sequence:
            found.append(instrument.meas(plan.settle_rounds, plan.setting(name, code)))
            found.append(instrument.meas(plan.rounds, plan.setting(name, code)))
    except InstrumentError as err:
        return found, f"stopped after {len(found)} MEAS takes: {err}"
    except KeyboardInterrupt:
        return found, f"stopped after {len(found)} MEAS takes: operator"
    return found, None


def fake_params(vcc: float = FakeBench.vcc) -> circuit.CircuitParams:
    """The fake L1 built from placement.csv's parts (nominal where not measured), Vos 0."""
    ohms, _ = l1_model.placement_ohms(placement.read(paths.PLACEMENT_CSV))
    ids = {p.id for p in l1_model.l1_positions()}
    return circuit.CircuitParams(
        ohms={k: v for k, v in ohms.items() if k in ids},
        vos=dict.fromkeys(pos.OPAMPS, 0.0),
        v_ref=vcc / 2,
        v_5v=vcc,
    )


def describe(plan: Plan) -> str:
    """One paragraph for the operator: what is swept, what is held, where each lead goes."""
    held = [f"{x}={c}" for x, c in zip(INPUT_NAMES, plan.rest, strict=True) if c != 2048]
    leads = ", ".join(f"{node} on {column}" for column, node in plan.probes)
    who = f"{plan.experiment} {plan.neuron or ''}".strip()
    return (
        f"{who}: sweep {' then '.join(plan.swept)} over {len(plan.codes)} codes up and down "
        f"({len(plan.sequence)} points); held: {', '.join(held) or 'none'}; leads: {leads}"
    )


def make_plan(args: argparse.Namespace) -> Plan:
    """The plan the command line asks for."""
    if args.command == "c2":
        return c2_plan(tuple(args.xbar))
    choice = choose(args.neuron, l1_model.l1_positions(), args.input)
    if not choice.enough:
        print(
            f"l1_sweep: {args.neuron} reaches only {choice.off_v:.2f} V below and "
            f"{choice.on_v:.2f} V above its kink within Q3's range; its off level starts "
            f"{off_from_v(args.neuron)} V below the kink (DR-20, DR-35)",
            file=sys.stderr,
        )
    return c4_plan(choice, args.neuron, None if args.out == "none" else args.out)


def take_run(args: argparse.Namespace) -> int:
    """Print the plan; unless --show, take it; exit 1 if it stopped early."""
    plan = make_plan(args)
    print(describe(plan))
    if args.show:
        return 0
    config.load_env()
    port = args.port or config.serial_port()
    if port and args.power is None:
        print("l1_sweep: --power is required on the real Uno", file=sys.stderr)
        return 2
    when = local_now()
    fake = FakeBench(
        boards=frozenset(args.boards), adc="diff4", probes=plan.probes, params=fake_params()
    )
    instrument = open_instrument(port, fake)
    try:
        version = instrument.version()
        if version.layout.name != plan.adc:
            print(f"l1_sweep: the Uno runs {version.layout.name}; L1 sweeps need diff4")
            return 2
        found, stopped = acquire(instrument, plan)
    finally:
        instrument.close()
    meta = runs.build_metadata(
        experiment=plan.experiment,
        when=when,
        version=version,
        boards=args.boards,
        power=args.power if port else runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes="; ".join(n for n in (describe(plan), args.notes) if n)
        + (f" [{stopped}]" if stopped else ""),
        fake=instrument.is_fake,
    )
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "plan.json": plan.to_json(),
    }
    if found:
        files["meas.csv"] = csv_text(found, channels.layout(plan.adc))
    folder = runs.write_run(args.out_dir or (paths.RAW_DIR if port else FAKE_RUNS_DIR), meta, files)
    print(f"l1_sweep: wrote {folder}")
    if stopped:
        print(f"l1_sweep: {stopped}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """`l1_sweep c2 --xbar ...` or `l1_sweep c4 --neuron hN`; results from `make results`."""
    parser = argparse.ArgumentParser(description="L1 sweeps: C2 (6.5) and C4 (6.8)")
    commands = parser.add_subparsers(dest="command", required=True)
    c2 = commands.add_parser("c2", help="input inverters: x-bar leads on y1-y3")
    c2.add_argument("--xbar", nargs="+", choices=pos.L1_INVERTERS, required=True)
    c4 = commands.add_parser("c4", help="one hidden neuron: (-) on spare, output on a y")
    c4.add_argument("--neuron", choices=HIDDEN_NAMES, required=True)
    c4.add_argument("--input", choices=INPUT_NAMES, help="else the plan's choice")
    c4.add_argument(
        "--out", choices=(*OUT_COLUMNS, "none"), default=DEFAULT_OUT_COLUMN, help="output lead"
    )
    for sub in (c2, c4):
        sub.add_argument("--show", action="store_true", help="print the plan and stop")
        sub.add_argument("--power", choices=runs.POWER, help="required on the real Uno")
        sub.add_argument("--notes", default="")
        sub.add_argument("--boards", nargs="+", choices=runs.BOARDS, default=["IO", "L1"])
        sub.add_argument("--port", help="serial port (else KIRIS_PORT; neither: the fake)")
        sub.add_argument("--out-dir", type=Path, help="parent folder (default data/raw/)")
    return take_run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
