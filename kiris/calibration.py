"""C0 calibration files: write once, load the newest (Q11, roadmap 3.6).

Each C0 run that passes gives one file, `data/calibration/C0/<run_id>.json`, never
overwritten (owner, 2026-12-11); the C0 repeat at the end of the project (roadmap
8.5) adds a second file. Conversions use the newest file unless told which one.

A file maps each channel's raw volts onto ADS #3 A3's scale (Q11: "relative to
ADS #3 A3"): volts = gain x code x LSB + offset_volts, as kiris.convert.Calibration.
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path

from kiris import paths
from kiris.convert import CHANNEL_NAMES, N_CHANNELS, Calibration

C0_DIR = paths.CALIBRATION_DIR / "C0"
KIND = "C0"
_STEM = re.compile(r"^(?P<base>C0_\d{4}-\d\d-\d\dT\d\d-\d\d)(?:-(?P<n>\d+))?$")


class CalibrationError(ValueError):
    """A calibration file is missing, malformed, or would be overwritten."""


def run_order(path: Path) -> tuple[str, int]:
    """Run IDs sort by time; a same-minute `-2` suffix comes after its base (kiris.runs)."""
    match = _STEM.match(path.stem)
    if match is None:
        raise CalibrationError(f"{path.name}: not a C0 run ID")
    return match["base"], int(match["n"] or 1)


def c0_files(directory: Path = C0_DIR) -> list[Path]:
    """Every C0 calibration file, oldest first."""
    if not directory.is_dir():
        return []
    return sorted(directory.glob("C0_*.json"), key=run_order)


def validate(doc: Mapping[str, object]) -> list[str]:
    """Problems with a calibration document; empty if it is usable."""
    errors: list[str] = []
    if doc.get("kind") != KIND:
        errors.append(f"kind must be {KIND!r}")
    if doc.get("channels") != list(CHANNEL_NAMES):
        errors.append(f"channels must be {list(CHANNEL_NAMES)} (Q10 order)")
    for key in ("gain", "offset_volts"):
        values = doc.get(key)
        if not (
            isinstance(values, list)
            and len(values) == N_CHANNELS
            and all(isinstance(v, int | float) for v in values)
        ):
            errors.append(f"{key} must be {N_CHANNELS} numbers")
    if not isinstance(doc.get("run_id"), str):
        errors.append("run_id must be a string")
    if doc.get("passed") is not True:
        errors.append("only a passing C0 run becomes a calibration file")
    return errors


def to_calibration(doc: Mapping[str, object]) -> Calibration:
    """The Calibration a document describes."""
    errors = validate(doc)
    if errors:
        raise CalibrationError("; ".join(errors))
    gain = doc["gain"]
    offset = doc["offset_volts"]
    assert isinstance(gain, list) and isinstance(offset, list)  # checked by validate
    return Calibration(
        gain=tuple(float(v) for v in gain), offset_volts=tuple(float(v) for v in offset)
    )


def read(path: Path) -> dict[str, object]:
    """A calibration file, checked."""
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict):
        raise CalibrationError(f"{path.name}: not a JSON object")
    errors = validate(doc)
    if errors:
        raise CalibrationError(f"{path.name}: " + "; ".join(errors))
    if doc["run_id"] != path.stem:
        raise CalibrationError(f"{path.name}: run_id {doc['run_id']} doesn't match the name")
    return doc


def save(doc: Mapping[str, object], directory: Path = C0_DIR) -> Path:
    """Write `<run_id>.json`; refuse if it exists (calibration files are never rewritten)."""
    errors = validate(doc)
    if errors:
        raise CalibrationError("; ".join(errors))
    path = directory / f"{doc['run_id']}.json"
    run_order(path)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as handle:  # exclusive create: never overwrite
            handle.write(json.dumps(doc, indent=2) + "\n")
    except FileExistsError as err:
        raise CalibrationError(f"{path} exists; calibration files are never rewritten") from err
    return path


def newest(directory: Path = C0_DIR) -> Path:
    """The newest C0 file; CalibrationError if C0 has not been run."""
    files = c0_files(directory)
    if not files:
        raise CalibrationError(f"no C0 calibration in {directory} (C0 not run yet)")
    return files[-1]


def load_c0(path: Path | None = None, directory: Path = C0_DIR) -> Calibration:
    """A C0 calibration: the named file, else the newest one."""
    return to_calibration(read(path or newest(directory)))
