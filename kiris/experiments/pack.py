"""Select sorted 10k pack parts from JIG runs (Q7, DR-13, DR-21; roadmap 4.3).

Raw codes stay in the run folders. Each take becomes the mean of its per-round
R_part/R_gold ratios. Selection uses those ratios; placement's measured_ohms is
ratio times the nominal 10k GOLD value, as specified in the C2 handoff.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from kiris import paths, placement, positions, runs
from kiris.convert import jig_ratio
from kiris.experiments import pack_report
from kiris.rawdata import load_jig_run

PART_NUMBERS = frozenset(range(1, 41))
MIN_RATIO = 0.98
MAX_RATIO = 1.02
MIN_ROUNDS = 20  # DR-21
JIG_CODE = 2500  # Q7 and the pack-sort handoff, on CH 6
MIN_USABLE = 25  # one divider pair, eight inverter pairs, seven Rf parts
MAX_PAIR_MISMATCH_PERCENT = 0.05  # roadmap 4.3
GOLD_NOMINAL_OHMS = pack_report.GOLD_NOMINAL_OHMS
PACK_NOTE = re.compile(r"\b10k\s+pack\s*#(\d{1,2})\s*-\s*#(\d{1,2})\b", re.I)
JIG_NOTE = re.compile(r"\bjig\s+(?:g10/g15|h10/h15)\b", re.I)
# "take k = part #k", "#(20+k)" as written at the bench, or the handoff's "#(NN-1+k)"
TAKE_NOTE = re.compile(
    r"take\s+k\s*=\s*part\s*#\s*(?:k\b|\(\s*(\d{1,2}|NN\s*-\s*1)\s*\+\s*k\s*\))", re.I
)
REMEASURE_FILE = paths.DATA_DIR / "build" / "pack_remeasure.json"
RF_IDS = tuple(
    [f"L1.{name}.rf" for name in ("h1", "h2", "h3", "h4")]
    + [f"L2.{name}.rf" for name in ("y1", "y2", "y3")]
)
INVERTER_IDS = tuple(
    [f"L1.{name}" for name in positions.L1_INVERTERS]
    + [f"L2.{name}" for name in positions.L2_INVERTERS]
)


class PackError(ValueError):
    """A pack run or selection is incomplete, ambiguous, or outside its checks."""


@dataclass(frozen=True)
class Reading:
    """One part's take mean, with its source and run order."""

    number: int
    ratio: float
    run: str
    take: int
    date: datetime
    suffix: int
    round_sd_percent: float = 0.0
    remeasure: str | None = None  # why the bench asked for a re-measure, if it did


@dataclass(frozen=True)
class Assignment:
    """One selected part and its bag; divider parts have no position ID yet."""

    bag: str
    reading: Reading
    position_id: str | None


@dataclass(frozen=True)
class Selection:
    """The chosen parts, exclusions, and largest pair mismatch."""

    assignments: tuple[Assignment, ...]
    excluded: tuple[Reading, ...]
    median_ratio: float
    max_pair_mismatch_percent: float


def _note_range(notes: str, run: str) -> range:
    match = PACK_NOTE.search(notes)
    take = TAKE_NOTE.search(notes)
    if match is None or JIG_NOTE.search(notes) is None or take is None:
        raise PackError(f"{run}: notes need a 10k pack range, take mapping, and jig holes")
    if (
        re.search(r"by the leads", notes, re.I) is None
        or re.search(r"3\s*min(?:ute)?s?\s*wait", notes, re.I) is None
    ):
        raise PackError(f"{run}: notes need 'by the leads, 3 min wait' (DR-21)")
    start, stop = (int(value) for value in match.groups())
    if start < 1 or stop > 40 or start > stop:
        raise PackError(f"{run}: part range must be within #1-#40 and ascending")
    offset = take.group(1)
    if offset is not None and offset.isdigit() and int(offset) != start - 1:
        raise PackError(f"{run}: take mapping #({offset}+k) does not start at part #{start}")
    return range(start, stop + 1)


def load_remeasure(path: Path = REMEASURE_FILE) -> dict[str, dict[int, str]]:
    """Takes the bench flagged after the run, by run ID then take (raw stays unchanged)."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    flags: dict[str, dict[int, str]] = {}
    for run_id, entry in data.items():
        reason = str(entry["reason"])
        flags[str(run_id)] = {int(take): reason for take in entry["takes"]}
    return flags


def _run_suffix(run: str) -> int:
    match = re.fullmatch(r"Pack_\d{4}-\d{2}-\d{2}T\d{2}-\d{2}(?:-(\d+))?", run)
    if match is None:
        raise PackError(f"{run}: invalid Pack run ID")
    return int(match.group(1)) if match.group(1) else 1


def load_readings(
    folders: Sequence[Path], remeasure: Mapping[str, Mapping[int, str]] | None = None
) -> dict[int, Reading]:
    """Load Pack JIG runs, taking a later run for a remeasured part (DR-21)."""
    flags = remeasure or {}
    by_number: dict[int, Reading] = {}
    for folder in folders:
        run = load_jig_run(folder)  # metadata, CSV, and serial log must agree
        run_id = folder.name
        if run.meta["experiment"] != "Pack" or runs.stopped_early(run.meta):
            raise PackError(f"{run_id}: expected a complete Pack run")
        part_numbers = _note_range(str(run.meta["notes"]), run_id)
        if len(part_numbers) != len(run.takes):
            raise PackError(
                f"{run_id}: notes name {len(part_numbers)} parts but run has {len(run.takes)} takes"
            )
        date = datetime.fromisoformat(str(run.meta["date"]))
        for number, take_number, codes, dac in zip(
            part_numbers, range(1, len(run.takes) + 1), run.takes, run.codes, strict=True
        ):
            if dac != JIG_CODE or len(codes) < MIN_ROUNDS:
                raise PackError(
                    f"{run_id} take {take_number}: need CH 6 code 2500 and at least 20 rounds"
                )
            ratios = jig_ratio(codes)
            ratio = float(np.mean(ratios))
            if not np.isfinite(ratio) or ratio <= 0:
                raise PackError(f"{run_id} take {take_number}: invalid jig ratio {ratio}")
            reading = Reading(
                number,
                ratio,
                run_id,
                take_number,
                date,
                _run_suffix(run_id),
                float(np.std(ratios, ddof=1) / ratio * 100),
                flags.get(run_id, {}).get(take_number),
            )
            previous = by_number.get(number)
            if previous is not None:
                order = (reading.date, reading.suffix)
                prior_order = (previous.date, previous.suffix)
                if order == prior_order:
                    raise PackError(f"part #{number}: duplicate without a later redo")
                if order < prior_order:
                    continue
            by_number[number] = reading
    missing = sorted(PART_NUMBERS - by_number.keys())
    if missing:
        raise PackError("missing part readings: " + ", ".join(f"#{n}" for n in missing))
    return by_number


def pair_mismatch_percent(a: Reading, b: Reading) -> float:
    """Absolute ratio gap as a percent of the pair's mean ratio (roadmap 4.3)."""
    return 200.0 * abs(a.ratio - b.ratio) / (a.ratio + b.ratio)


def _best_pair(remaining: Mapping[int, Reading]) -> tuple[Reading, Reading]:
    pair = min(
        combinations(sorted(remaining), 2),
        key=lambda ids: (pair_mismatch_percent(remaining[ids[0]], remaining[ids[1]]), ids),
    )
    return remaining[pair[0]], remaining[pair[1]]


def select(readings: Mapping[int, Reading]) -> Selection:
    """Choose the divider, eight disjoint inverter pairs, then seven Rf parts (Q7)."""
    unexpected = sorted(readings.keys() - PART_NUMBERS)
    if unexpected:
        raise PackError("unexpected part numbers: " + ", ".join(f"#{n}" for n in unexpected))
    missing = sorted(PART_NUMBERS - readings.keys())
    if missing:
        raise PackError("missing part readings: " + ", ".join(f"#{n}" for n in missing))
    all_median = float(median(readings[n].ratio for n in sorted(PART_NUMBERS)))
    excluded = tuple(
        readings[n] for n in sorted(PART_NUMBERS) if not MIN_RATIO <= readings[n].ratio <= MAX_RATIO
    )
    remaining = {
        n: readings[n] for n in sorted(PART_NUMBERS) if MIN_RATIO <= readings[n].ratio <= MAX_RATIO
    }
    excluded_ids = ", ".join(f"#{r.number}" for r in excluded) or "none"
    if len(remaining) < MIN_USABLE:
        raise PackError(
            f"only {len(remaining)} usable parts; need at least {MIN_USABLE}; "
            f"excluded: {excluded_ids}"
        )
    assignments: list[Assignment] = []
    pairs: list[tuple[str, tuple[Reading, Reading]]] = []
    divider = _best_pair(remaining)
    pairs.append(("DIV", divider))
    for reading in divider:
        assignments.append(Assignment("DIV", reading, None))
        del remaining[reading.number]
    for inverter in INVERTER_IDS:
        pair = _best_pair(remaining)
        label = inverter.split(".")[1].removesuffix("bar")
        pairs.append((f"INV-{label}", pair))
        for suffix, reading in zip(("a", "b"), pair, strict=True):
            assignments.append(
                Assignment(f"INV-{label} {suffix}", reading, f"{inverter}.r{suffix}")
            )
            del remaining[reading.number]
    closest = sorted(remaining.values(), key=lambda r: (abs(r.ratio - all_median), r.number))[:7]
    for position_id, reading in zip(RF_IDS, sorted(closest, key=lambda r: r.number), strict=True):
        label = position_id.split(".")[1]
        assignments.append(Assignment(f"RF-{label}", reading, position_id))
    worst_label, worst_pair = max(pairs, key=lambda item: pair_mismatch_percent(*item[1]))
    largest = pair_mismatch_percent(*worst_pair)
    if largest > MAX_PAIR_MISMATCH_PERCENT:
        raise PackError(
            f"largest pair mismatch {largest:.5f}% ({worst_label} "
            f"#{worst_pair[0].number}/#{worst_pair[1].number}) exceeds "
            f"{MAX_PAIR_MISMATCH_PERCENT:.2f}%; excluded: {excluded_ids}"
        )
    return Selection(tuple(assignments), excluded, all_median, largest)


def filled_placement(rows: list[placement.Row], selection: Selection) -> list[placement.Row]:
    """Fill only empty fixed-part cells; preserve every other placement row (DR-13)."""
    assigned = {
        a.position_id: a.reading for a in selection.assignments if a.position_id is not None
    }
    if len(assigned) != 23:
        raise PackError("selection must assign exactly 23 position IDs")
    by_id = {row.position_id: row for row in rows}
    if len(by_id) != len(rows):
        raise PackError("placement.csv has duplicate position IDs")
    missing = sorted(assigned.keys() - by_id.keys())
    if missing:
        raise PackError("placement.csv lacks assigned IDs: " + ", ".join(missing))
    for position_id in assigned:
        row = by_id[position_id]
        if row.source != placement.SORTED_PACK or row.measured_ohms or row.measured_run or row.rows:
            raise PackError(f"{position_id}: placement row is filled or is not a sorted-pack part")
    return [
        replace(
            row,
            measured_ohms=f"{assigned[row.position_id].ratio * GOLD_NOMINAL_OHMS:.6f}",
            measured_run=f"{assigned[row.position_id].run}#take{assigned[row.position_id].take}",
        )
        if row.position_id in assigned
        else row
        for row in rows
    ]


def _protected_output(path: Path) -> bool:
    return any(
        path.resolve().is_relative_to(root.resolve())
        for root in (paths.RAW_DIR, paths.CALIBRATION_DIR)
    )


def main(argv: list[str] | None = None) -> int:
    """Select the pack from raw runs; placement changes only with --write-placement."""
    parser = argparse.ArgumentParser(description="Select matched 10k pack parts from JIG runs")
    parser.add_argument("action", choices=["select"])
    parser.add_argument("--raw-dir", type=Path, default=paths.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "pack")
    parser.add_argument("--placement", type=Path, default=paths.PLACEMENT_CSV)
    parser.add_argument("--write-placement", action="store_true")
    parser.add_argument("--remeasure", type=Path, default=REMEASURE_FILE)
    args = parser.parse_args(argv)
    try:
        if _protected_output(args.out_dir) or (
            args.write_placement and _protected_output(args.placement)
        ):
            raise PackError("output cannot be inside data/raw or data/calibration")
        folders = sorted(p for p in args.raw_dir.glob("Pack_*") if p.is_dir())
        selection = select(load_readings(folders, load_remeasure(args.remeasure)))
        updated = (
            filled_placement(placement.read(args.placement), selection)
            if args.write_placement
            else None
        )
        pack_report.write_results(selection, args.out_dir)
        if updated is not None:
            pack_report.atomic_write(args.placement, placement.to_text(updated))
    except (PackError, OSError, ValueError) as error:
        print(f"pack: {error}", file=sys.stderr)
        return 1
    print(
        f"pack: {len(selection.excluded)} excluded; "
        f"largest pair mismatch {selection.max_pair_mismatch_percent:.5f}%"
    )
    for assignment in selection.assignments:
        if assignment.reading.remeasure is not None:
            print(
                f"pack: re-measure #{assignment.reading.number} ({assignment.bag}): "
                f"{assignment.reading.remeasure}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
