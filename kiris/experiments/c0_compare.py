"""Compare a new C0 calibration with an older one, channel by channel (Q11, DR-17, DR-20).

Each chip's mean offset change is flagged over CHIP_OFFSET_LIMIT_MV (DR-26: then
re-fit and re-pin before other runs; report only, the exit code doesn't change).
Made for the C0 repeat after board E's rewire (2026-12-13): which channels moved,
by how much, and whether ADS #1's high gain and the A0 slot dip (DR-17) are still
there. Nothing here writes a calibration file or changes the pin in
`data/build/bench.json`: re-pinning is a calibration change the owner decides
(AGENTS.md stop-and-ask 3, DR-20).

Each file maps a channel's raw volts V onto ADS #3 A3's scale, gain x V + offset,
so two files differ at V by d_gain x V + d_offset. A3 is gain 1, offset 0 in both
by definition.

    .venv/bin/python -m kiris.experiments.c0 compare data/raw/C0_<...>
    .venv/bin/python -m kiris.experiments.c0 compare data/calibration/C0/C0_<...>.json \\
        --against data/calibration/C0/C0_<...>.json
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from kiris import calibration, paths
from kiris.convert import CHANNEL_NAMES, REF_INDEX, FloatArray
from kiris.experiments.c0_analysis import CHIPS, RESIDUAL_LIMIT_MV
from kiris.experiments.c0_report import analyse_folder

LEVELS_V = (1.0, 2.5, 4.0)  # C0's range (Q11) and its middle
MOVED_AT_V = 2.5
CHIP_OFFSET_LIMIT_MV = 1.0  # DR-26: a chip offset moved more than this means re-fit and re-pin
RESULTS_C0 = paths.RESULTS_DIR / "C0"


@dataclass(frozen=True)
class Cal:
    """One calibration's gains and offsets, with where it came from."""

    name: str
    gain: tuple[float, ...]
    offset_volts: tuple[float, ...]
    passed: bool


@dataclass(frozen=True)
class C0Comparison:
    """New against old, per channel and per chip."""

    new: str
    old: str
    new_passed: bool
    channels: list[str]
    gain_change_ppm: list[float]
    offset_change_mv: list[float]
    levels_v: list[float]
    change_at_level_mv: list[list[float]]  # [level][channel]
    moved: list[str]  # |change| at MOVED_AT_V over RESIDUAL_LIMIT_MV
    chip_gain_old: list[float]
    chip_gain_new: list[float]
    chip_gain_change_pct: list[float]
    ads1_high_old_pct: float  # ADS #1 against the mean of #2 and #3
    ads1_high_new_pct: float
    a0_low_old_pct: list[float]  # per chip: A0 against the mean of A1-A3
    a0_low_new_pct: list[float]
    chip_offset_change_mv: list[float]  # DR-26: per chip, mean change of the offset correction
    chip_offset_range_mv: list[list[float]]  # per chip, [smallest, largest] channel change
    chip_offset_moved: list[str]  # chips over CHIP_OFFSET_LIMIT_MV


def _chips(gain: FloatArray) -> FloatArray:
    return np.array([np.mean(gain[list(c)]) for c in CHIPS])


def ads1_high_pct(gain: FloatArray) -> float:
    """How much ADS #1 reads above #2 and #3 (DR-17), from the chip mean gains, in %.

    A channel that reads high needs a gain below 1, so this is mean(#2, #3) / #1 - 1.
    """
    chip = _chips(gain)
    return float((np.mean(chip[1:]) / chip[0] - 1) * 100)


def a0_low_pct(gain: FloatArray) -> list[float]:
    """Per chip, how much A0 reads below A1-A3 (the A0 slot dip, DR-17), in %."""
    return [float((gain[c[0]] / np.mean(gain[list(c[1:])]) - 1) * 100) for c in CHIPS]


def chip_offsets(d_offset_mv: FloatArray) -> tuple[list[float], list[list[float]]]:
    """DR-26: each chip's mean offset change and its channels' range; A3 (ref) left out."""
    means, ranges = [], []
    for c in CHIPS:
        k = [i for i in c if i != REF_INDEX]
        means.append(float(np.mean(d_offset_mv[k])))
        ranges.append([float(np.min(d_offset_mv[k])), float(np.max(d_offset_mv[k]))])
    return means, ranges


def compare(new: Cal, old: Cal) -> C0Comparison:
    """Every change from `old` to `new` (pure)."""
    g_new, g_old = np.array(new.gain), np.array(old.gain)
    o_new, o_old = np.array(new.offset_volts), np.array(old.offset_volts)
    d_gain, d_offset = g_new - g_old, o_new - o_old
    at_level = [(d_gain * v + d_offset) * 1e3 for v in LEVELS_V]
    mid = (d_gain * MOVED_AT_V + d_offset) * 1e3
    chip_old, chip_new = _chips(g_old), _chips(g_new)
    off_mean, off_range = chip_offsets(d_offset * 1e3)
    return C0Comparison(
        new=new.name,
        old=old.name,
        new_passed=new.passed,
        channels=list(CHANNEL_NAMES),
        gain_change_ppm=[float(v) for v in d_gain * 1e6],
        offset_change_mv=[float(v) for v in d_offset * 1e3],
        levels_v=list(LEVELS_V),
        change_at_level_mv=[[float(v) for v in row] for row in at_level],
        moved=[
            CHANNEL_NAMES[k]
            for k in range(len(CHANNEL_NAMES))
            if k != REF_INDEX and abs(mid[k]) > RESIDUAL_LIMIT_MV
        ],
        chip_gain_old=[float(v) for v in chip_old],
        chip_gain_new=[float(v) for v in chip_new],
        chip_gain_change_pct=[float(v) for v in (chip_new / chip_old - 1) * 100],
        ads1_high_old_pct=ads1_high_pct(g_old),
        ads1_high_new_pct=ads1_high_pct(g_new),
        a0_low_old_pct=a0_low_pct(g_old),
        a0_low_new_pct=a0_low_pct(g_new),
        chip_offset_change_mv=off_mean,
        chip_offset_range_mv=off_range,
        chip_offset_moved=[
            f"ADS #{i + 1}" for i, v in enumerate(off_mean) if abs(v) > CHIP_OFFSET_LIMIT_MV
        ],
    )


def from_file(path: Path) -> Cal:
    """A calibration file (only passing runs have one)."""
    doc = calibration.read(path)
    cal = calibration.to_calibration(doc)
    return Cal(path.stem, cal.gain, cal.offset_volts, passed=True)


def from_run(folder: Path) -> Cal:
    """A C0 run folder, fitted afresh; it may not pass, which the report says."""
    result = analyse_folder(folder)
    return Cal(folder.name, tuple(result.gain), tuple(result.offset_volts), result.passed)


def source(path: Path) -> Cal:
    """A run folder or a calibration file."""
    return from_run(path) if path.is_dir() else from_file(path)


def write(result: C0Comparison, out: Path = RESULTS_C0) -> Path:
    """results/C0/<new>/compare_<old>.json"""
    folder = out / result.new
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"compare_{result.old}.json"
    path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    return path


def report(result: C0Comparison) -> str:
    """The console report."""
    lines = [f"C0 compare: {result.new} against {result.old}"]
    if not result.new_passed:
        lines.append("  warning: the new run does not meet the C0 checks (not a calibration)")
    header = " ".join(f"{v:>4.1f} V" for v in result.levels_v)
    lines.append(f"  channel  gain ppm  offset mV  change mV at {header}")
    for k, name in enumerate(result.channels):
        if k == REF_INDEX:
            continue
        at = " ".join(f"{row[k]:+6.2f}" for row in result.change_at_level_mv)
        lines.append(
            f"  {name:<7} {result.gain_change_ppm[k]:+9.0f} {result.offset_change_mv[k]:+10.3f}"
            f"               {at}"
        )
    moved = ", ".join(result.moved) or "none"
    lines.append(f"  moved over {RESIDUAL_LIMIT_MV} mV at {MOVED_AT_V} V: {moved}")
    for i in range(len(CHIPS)):
        lines.append(
            f"  ADS #{i + 1} mean gain {result.chip_gain_old[i]:.5f} -> "
            f"{result.chip_gain_new[i]:.5f} ({result.chip_gain_change_pct[i]:+.3f}%); "
            f"A0 low {result.a0_low_old_pct[i]:+.3f}% -> {result.a0_low_new_pct[i]:+.3f}%"
        )
    for i, (mean, (lo, hi)) in enumerate(
        zip(result.chip_offset_change_mv, result.chip_offset_range_mv, strict=True)
    ):
        flag = f"  OVER {CHIP_OFFSET_LIMIT_MV:g} mV" if abs(mean) > CHIP_OFFSET_LIMIT_MV else ""
        way = "higher" if mean < 0 else "lower"  # a correction down means the chip reads up
        lines.append(
            f"  ADS #{i + 1} offset {mean:+.2f} mV (channels {lo:+.2f}..{hi:+.2f}; "
            f"reads {abs(mean):.2f} mV {way}){flag}"
        )
    lines.append(
        f"  ADS #1 high against #2/#3: {result.ads1_high_old_pct:+.3f}% -> "
        f"{result.ads1_high_new_pct:+.3f}%"
    )
    return "\n".join(lines)


def compare_command(new: Path, against: Path | None, out: Path | None) -> int:
    """`c0 compare`: against the file bench.json pins unless told otherwise (DR-20)."""
    from kiris.experiments.bench_model import pinned_calibration

    old_path = against or pinned_calibration()
    result = compare(source(new), source(old_path))
    print(report(result))
    print(f"c0: wrote {write(result, out or RESULTS_C0)}")
    print("c0: nothing re-pinned; changing bench.json's C0 file is the owner's decision (DR-20)")
    return 0
