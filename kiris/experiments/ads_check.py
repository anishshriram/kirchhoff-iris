"""ADS #2 diagnostic: two ADC channels on one node, before and after swapping their wires.

C1_2026-12-12T18-37 read h (ADS #2 A0) 4.6 mV above the op-amp output (ADS #2 A3)
with C0 applied (raw +2.7 mV), although a jumper made them one node carrying no
current. This splits that gap into two parts (Q11: measured, nothing fitted):

- a **channel** part c that stays with the ADC input whatever is wired to it
  (an offset or gain change since C0);
- a **wire** part w that travels with the wire (a contact, a wrong hole, a
  different node).

With channels a and b, the gap a - b reads c + w before the swap and c - w after
it, so c = (before + after) / 2 and w = (before - after) / 2. Each is reported
raw and with the C0 file `data/build/bench.json` pins (DR-20). DMM readings of
the node minus ref, if given, show which channel agrees with the meter.

Runs may be se3 or diff4 (DR-29), all of one layout. In diff4, a - ref is read
differentially on a's own chip; the C0 rows need a pin of the same layout and are
left out, with a note, when the pin is of the other.

    .venv/bin/python -m kiris.experiments.ads_check --before data/raw/ADS_<...> \\
        --swapped data/raw/ADS_<...> [--a h1 --b h4] [--dmm-mv 5.1]
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import channels
from kiris.convert import Calibration, IntArray, node_minus_ref
from kiris.rawdata import load_meas_run

NAMES = sorted(
    {n for lay in channels.LAYOUTS.values() for n in lay.names if not n.startswith("ref")}
)

# A part counts when it is clear of both the take-to-take noise and C0's own
# residual limit (roadmap 3.6: 0.25 mV).
SIGMAS = 3.0
FLOOR_MV = 0.25


@dataclass(frozen=True)
class Gap:
    """Channel a minus channel b, and each minus ref, over the takes of some runs (mV)."""

    a_minus_ref: float
    b_minus_ref: float
    a_minus_b: float
    a_minus_b_se: float  # standard error of the mean over takes
    takes: int


@dataclass(frozen=True)
class Split:
    """The gap split into a channel part and a wire part (mV), with the verdict."""

    before: float
    after: float
    channel: float
    wire: float
    se: float
    verdict: str


def gap(
    takes: list[IntArray],
    a: str,
    b: str,
    calibration: Calibration | None = None,
    layout: channels.Layout = channels.SE3,
) -> Gap:
    """Means over takes of a - ref, b - ref and a - b (mV); each take's mean is one sample.

    No calibration: raw codes.
    """
    per_take = []
    for codes in takes:
        rel = node_minus_ref(codes, layout, calibration)
        va, vb = float(rel[a].mean()) * 1e3, float(rel[b].mean()) * 1e3
        per_take.append((va, vb, va - vb))
    rows = np.array(per_take)
    n = len(rows)
    se = float(np.std(rows[:, 2], ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    a_ref, b_ref, a_b = (float(v) for v in rows.mean(axis=0))
    return Gap(a_ref, b_ref, a_b, a_minus_b_se=se, takes=n)


def _counts(value: float, se: float) -> bool:
    # With one take per side there is no spread (se NaN): only the floor applies.
    limit = FLOOR_MV if np.isnan(se) else max(SIGMAS * se, FLOOR_MV)
    return abs(value) > limit


def split(before: Gap, after: Gap) -> Split:
    """c = (before + after) / 2 stays with the channel; w = (before - after) / 2 moves with it."""
    channel = (before.a_minus_b + after.a_minus_b) / 2
    wire = (before.a_minus_b - after.a_minus_b) / 2
    se = float(np.hypot(before.a_minus_b_se, after.a_minus_b_se) / 2)
    found = [name for name, v in (("channel", channel), ("wire", wire)) if _counts(v, se)]
    verdict = {
        (): "neither: the channels agree within the noise and C0's residual limit",
        ("channel",): "channel: the gap stays with the ADC input (offset since C0)",
        ("wire",): "wire: the gap moves with the wire (contact, hole or node)",
        ("channel", "wire"): "both: part stays with the ADC input, part moves with the wire",
    }[tuple(found)]
    return Split(before.a_minus_b, after.a_minus_b, channel, wire, se, verdict)


def load_takes(folders: list[Path]) -> tuple[list[IntArray], channels.Layout]:
    """Every MEAS take of the given runs but a DR-30 hold; they must share one ADC layout."""
    loaded = [load_meas_run(folder, frozenset(channels.LAYOUTS)) for folder in folders]
    layouts = {run.layout.name for run in loaded}
    if len(layouts) != 1:
        raise ValueError(f"runs mix ADC layouts {sorted(layouts)} (DR-29)")
    return [take for run in loaded for take in run.measured_takes], loaded[0].layout


def report(
    a: str, b: str, gaps: dict[str, Gap], splits: dict[str, Split], dmm_mv: float | None
) -> str:
    """The console report: raw and C0 for each step, then the split."""
    lines = [f"ADS check: {a} (a) against {b} (b), one node"]
    for label, g in gaps.items():
        line = (
            f"  {label:<14} a-ref {g.a_minus_ref:+7.2f}  b-ref {g.b_minus_ref:+7.2f}  "
            f"a-b {g.a_minus_b:+6.2f} mV, se {g.a_minus_b_se:.2f} ({g.takes} takes)"
        )
        if dmm_mv is not None and label.endswith("C0"):
            line += f"; vs DMM a {g.a_minus_ref - dmm_mv:+.2f}, b {g.b_minus_ref - dmm_mv:+.2f}"
        lines.append(line)
    for label, s in splits.items():
        se = "n/a" if np.isnan(s.se) else f"{s.se:.2f}"
        lines.append(f"  {label:<4} channel {s.channel:+.2f}, wire {s.wire:+.2f} +- {se} mV")
        lines.append(f"       {s.verdict}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Analyse the before and swapped runs; prints the split, writes nothing."""
    parser = argparse.ArgumentParser(description="two ADC channels on one node, wires swapped")
    parser.add_argument("--before", type=Path, nargs="+", required=True, help="MEAS runs")
    parser.add_argument("--swapped", type=Path, nargs="+", required=True, help="MEAS runs")
    parser.add_argument("--a", default="h1", choices=NAMES, help="default h1 (ADS #2 A0)")
    parser.add_argument("--b", default="h4", choices=NAMES, help="default h4 (se3: ADS #2 A3)")
    parser.add_argument("--dmm-mv", type=float, help="DMM reading of the node minus ref (mV)")
    parser.add_argument(
        "--calibration", type=Path, help="C0 file (default: the pin in force for --before)"
    )
    args = parser.parse_args(argv)
    from kiris import calibration
    from kiris.experiments.bench_model import pin_for_run

    # DR-26: the pin in force when the runs were taken, so an se3 run keeps its se3
    # pin after the first diff4 pin (DR-29). before=False always returns a pin.
    c0 = calibration.load_c0(args.calibration or pin_for_run(args.before[0].name))
    try:
        before, layout = load_takes(args.before)
        after, after_layout = load_takes(args.swapped)
        if after_layout is not layout:
            raise ValueError("the before and swapped runs are of different ADC layouts (DR-29)")
        for name in (args.a, args.b):
            layout.index(name)
    except ValueError as err:
        print(f"ads_check: {err}", file=sys.stderr)
        return 2
    steps: list[tuple[str, Calibration | None]] = [("raw", None)]
    if c0.adc == layout.name:
        steps.append(("C0", c0))
    else:
        print(f"ads_check: the C0 file is {c0.adc}, the runs {layout.name}: raw only (DR-29)")
    gaps: dict[str, Gap] = {}
    splits: dict[str, Split] = {}
    for label, cal in steps:
        gaps[f"before {label}"] = gap(before, args.a, args.b, cal, layout)
        gaps[f"swapped {label}"] = gap(after, args.a, args.b, cal, layout)
        splits[label] = split(gaps[f"before {label}"], gaps[f"swapped {label}"])
    print(report(args.a, args.b, gaps, splits, args.dmm_mv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
