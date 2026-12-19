"""Take MEAS or JIG rounds from the PC and keep every round in a new run folder.

Examples (real Uno only with KIRIS_PORT or --port; otherwise the fake):

    python -m kiris.capture jig 20 --code 2500 --takes 20 --experiment E0 --power "laptop battery"
    python -m kiris.capture meas 10 --set 2048 2048 2048 2048 --experiment E1 --power charger
    python -m kiris.capture meas 200 --set 1638 2048 2048 2048 --first-slot 1 --experiment SLOT ...
    python -m kiris.capture meas 200 --set 2048 2048 2048 2048 --takes 3 --experiment C1 ...

C1 always starts with the DR-30 hold (`--hold`, at least 200 rounds at rest): it is
take 1 of meas.csv and metadata.json's `hold` names it. If any wired node's node - ref
wanders 0.5 mV or more, C1 stops there (exit 1); `--hold` on other MEAS runs only warns.

Each take sends its DAC setting and the measure command back to back (DR-16), so
the 3 s fail-safe can't fire in between; between takes the operator may take as
long as needed. The run folder holds `metadata.json`, `serial.log` (every line
sent and received: the primary raw record) and `jig.csv` or `meas.csv` with the
raw codes (AGENTS.md hard rules 1 and 3). If the Uno fails mid-run, the takes so
far are still written, with the error in the notes, and the exit code is 1.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import channels, config, hold, paths, protocol, runs
from kiris.clock import local_now
from kiris.convert import LSB_VOLTS, jig_ratio
from kiris.instrument import Instrument, InstrumentError, Measurement, open_instrument
from kiris.rawdata import JIG_HEADER, meas_header

FAKE_RUNS_DIR = paths.REPO_ROOT / "build" / "fake-runs"  # git-ignored; never data/raw


@dataclass(frozen=True)
class TakeSummary:
    """Mean codes of one take and, for JIG, its ratio and per-round spread."""

    mean_codes: tuple[float, ...]
    ratio: float | None
    ratio_sd_percent: float | None


def summarize(take: Measurement) -> TakeSummary:
    """Mean of every channel; for a JIG take also R_test/R_gold and its 1-sigma spread (Q7)."""
    codes = np.array(take.rounds, dtype=np.float64)
    if take.kind != "JIG":
        return TakeSummary(tuple(codes.mean(axis=0)), None, None)
    ratios = jig_ratio(codes)
    spread = float(ratios.std(ddof=1) / ratios.mean() * 100) if len(ratios) > 1 else None
    return TakeSummary(tuple(codes.mean(axis=0)), float(ratios.mean()), spread)


def take_to_take_percent(summaries: Sequence[TakeSummary]) -> float | None:
    """1-sigma spread of the take mean ratios, in % (E0's repeatability figure)."""
    ratios = np.array([s.ratio for s in summaries if s.ratio is not None])
    return float(ratios.std(ddof=1) / ratios.mean() * 100) if len(ratios) > 1 else None


def csv_text(takes: Sequence[Measurement], layout: channels.Layout = channels.SE3) -> str:
    """Raw codes, one row per round: jig.csv, or meas.csv in `layout`'s node order."""
    lines: list[str] = []
    for t, take in enumerate(takes, start=1):
        rounds = [list(c) for c in take.rounds]
        if take.kind == "JIG":
            if not lines:
                lines.append(JIG_HEADER)
            setting = [take.dac[protocol.SPARE_MUX_CHANNEL]]
        else:
            if not lines:
                lines.append(meas_header(layout))
            setting = [take.dac[c] for c in protocol.DAC_MUX_CHANNELS]
            if any(len(c) != layout.width for c in rounds):
                raise ValueError(f"take {t}: MEAS rounds do not fit the {layout.name} layout")
            # DR-29: D lines come in wire order; the file keeps node order (still raw codes).
            rounds = channels.wire_to_node(rounds, layout).tolist() if rounds else []
        for r, codes in enumerate(rounds, start=1):
            lines.append(",".join(str(v) for v in (t, r, *setting, *codes)))
    return "\n".join(lines) + "\n"


def _print_take(number: int, take: Measurement, summary: TakeSummary) -> None:
    means = " ".join(f"{m:.1f}" for m in summary.mean_codes)
    print(f"take {number}: {len(take.rounds)} rounds, slow {take.slow}, mean codes {means}")
    if summary.ratio is not None:
        spread = (
            f", per-round sd {summary.ratio_sd_percent:.3f}%" if summary.ratio_sd_percent else ""
        )
        print(f"  ratio {summary.ratio:.5f}{spread}")
    else:
        sd_mv = np.array(take.rounds, dtype=np.float64).std(axis=0) * LSB_VOLTS * 1e3
        print("  sd mV " + " ".join(f"{v:.2f}" for v in sd_mv))


def run_takes(
    take: Callable[[], Measurement],
    takes: int,
    pause: Callable[[int], None],
) -> tuple[list[Measurement], str | None]:
    """Take `takes` measurements, pausing before each after the first; stop on an Uno fault."""
    done: list[Measurement] = []
    summaries: list[TakeSummary] = []
    for number in range(1, takes + 1):
        try:
            if number > 1:
                pause(number)
            measurement = take()
        except InstrumentError as err:
            return done, f"stopped at take {number}: {type(err).__name__}: {err}"
        except KeyboardInterrupt:
            return done, f"stopped at take {number}: interrupted by the operator"
        done.append(measurement)
        summaries.append(summarize(measurement))
        _print_take(number, measurement, summaries[-1])
    spread = take_to_take_percent(summaries)
    if spread is not None:
        print(f"take-to-take ratio sd: {spread:.3f}% over {len(summaries)} takes")
    return done, None


def _operator_pause(number: int) -> None:
    input(f"Take {number}: pull the part out, reinsert it, then press Enter ")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture MEAS or JIG rounds into a run folder")
    parser.add_argument("kind", choices=["jig", "meas"])
    parser.add_argument("rounds", type=int, help="rounds per take (1-10000)")
    parser.add_argument("--code", type=int, default=2500, help="JIG: spare DAC code (CH 6)")
    parser.add_argument("--set", type=int, nargs=4, metavar="C", help="MEAS: x1-x4 DAC codes")
    parser.add_argument("--takes", type=int, default=1, help="takes, with a pause between")
    parser.add_argument("--experiment", required=True, help="e.g. E0, E1")
    parser.add_argument("--power", choices=runs.POWER, help="required on the real Uno")
    parser.add_argument(
        "--boards", nargs="+", choices=runs.BOARDS, help="boards present (required on the real Uno)"
    )
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--first-slot",
        type=int,
        choices=range(protocol.N_SLOTS),
        help="diagnostic: start each round at this slot (ORDER; default 0)",
    )
    parser.add_argument(
        "--discard",
        type=int,
        choices=range(protocol.MAX_DISCARD + 1),
        help="conversions thrown away at each round start (ORDER; default 1, DR-27)",
    )
    parser.add_argument(
        "--hold",
        type=int,
        metavar="ROUNDS",
        help=f"MEAS: DR-30 hold at rest first (C1: always, at least {hold.HOLD_ROUNDS})",
    )
    parser.add_argument("--port", help="serial port (else KIRIS_PORT; neither: the fake)")
    parser.add_argument("--out", type=Path, help="parent folder (default data/raw/)")
    return parser


def main(argv: list[str] | None = None, pause: Callable[[int], None] = _operator_pause) -> int:
    """Command-line entry point; returns the exit code."""
    args = _parser().parse_args(argv)
    config.load_env()
    port = args.port or config.serial_port()
    if port and args.power is None:
        print("capture: --power is required on the real Uno", file=sys.stderr)
        return 2
    if port and args.boards is None:
        print("capture: --boards is required on the real Uno", file=sys.stderr)
        return 2
    if args.kind == "meas" and args.set is None:
        print("capture: meas needs --set c1 c2 c3 c4", file=sys.stderr)
        return 2
    hold_rounds = _hold_rounds(args.kind, args.experiment, args.hold)
    if isinstance(hold_rounds, str):
        print(f"capture: {hold_rounds}", file=sys.stderr)
        return 2
    boards = args.boards or (["IO", "JIG"] if args.kind == "jig" else ["IO"])
    out = args.out or (paths.RAW_DIR if port else FAKE_RUNS_DIR)
    when = local_now()
    instrument = open_instrument(port)
    try:
        if args.first_slot is not None or args.discard is not None:
            # Only sent when asked, so the firmware default (DR-27) applies otherwise; VER shows it.
            first = protocol.DEFAULT_FIRST_SLOT if args.first_slot is None else args.first_slot
            discard = protocol.DEFAULT_DISCARD if args.discard is None else args.discard
            instrument.order(first, discard)
        version = instrument.version()

        def take() -> Measurement:
            if args.kind == "jig":
                return instrument.jig(args.rounds, args.code)
            c1, c2, c3, c4 = args.set
            return instrument.meas(args.rounds, (c1, c2, c3, c4))

        held: list[Measurement] = []
        verdict: hold.HoldResult | None = None
        stopped: str | None = None
        if hold_rounds:
            held, verdict, stopped = _take_hold(
                instrument, hold_rounds, args.experiment, version, boards
            )
        if stopped is None and not (verdict and verdict.blocking and not verdict.ok):
            done, stopped = run_takes(take, args.takes, pause)
        else:
            done = []
        done = held + done
    finally:
        instrument.close()
    blocked = verdict is not None and verdict.blocking and not verdict.ok
    notes = args.notes + (f" [{stopped}]" if stopped else "")
    if blocked:
        notes += " [hold failed (DR-30): no C1 takes]"
    meta = runs.build_metadata(
        experiment=args.experiment,
        when=when,
        version=version,
        boards=boards,
        power=args.power if port else runs.FAKE_POWER,
        n_avg=args.rounds,
        notes=notes.strip(),
        fake=instrument.is_fake,
        hold=verdict.as_metadata(take=1) if verdict else None,
    )
    files = {"serial.log": "\n".join(line.format() for line in instrument.log) + "\n"}
    if done:
        files[f"{args.kind}.csv"] = csv_text(done, version.layout)
    folder = runs.write_run(out, meta, files)
    print(f"capture: wrote {folder}")
    if stopped:
        print(f"capture: {stopped}", file=sys.stderr)
        return 1
    if blocked:
        print("capture: the hold failed, so no C1 takes were measured (DR-30)", file=sys.stderr)
        return 1
    return 0


def _hold_rounds(kind: str, experiment: str, rounds: int | None) -> int | str | None:
    """Hold length for this run, or why the arguments are refused (DR-30)."""
    if kind != "meas":
        return "--hold is for MEAS runs" if rounds is not None else None
    if hold.is_blocking(experiment):
        rounds = hold.HOLD_ROUNDS if rounds is None else rounds
        if rounds < hold.HOLD_ROUNDS:
            return f"{experiment} needs a hold of at least {hold.HOLD_ROUNDS} rounds (DR-30)"
    if rounds is not None and rounds < hold.WINDOW_ROUNDS:
        return f"--hold needs at least {hold.WINDOW_ROUNDS} rounds (DR-30)"
    return rounds


def _take_hold(
    instrument: Instrument,
    rounds: int,
    experiment: str,
    version: protocol.Version,
    boards: Sequence[str],
) -> tuple[list[Measurement], hold.HoldResult | None, str | None]:
    """The hold take at rest and its verdict; or why the Uno stopped (DR-30)."""
    try:
        measurement = instrument.meas(rounds, hold.REST_CODES)
    except InstrumentError as err:
        return [], None, f"stopped in the hold: {type(err).__name__}: {err}"
    except KeyboardInterrupt:
        return [], None, "stopped in the hold: interrupted by the operator"
    layout = version.layout
    codes = channels.wire_to_node([list(c) for c in measurement.rounds], layout)
    nodes = hold.wired_nodes(layout, boards)
    verdict = hold.judge(codes, layout, blocking=hold.is_blocking(experiment), nodes=nodes)
    print(verdict.summary(), file=sys.stdout if verdict.ok else sys.stderr)
    return [measurement], verdict, None


if __name__ == "__main__":
    sys.exit(main())
