"""C0 calibration files: write once, newest by default, round trip (Q11)."""

import json
from pathlib import Path

import pytest

from kiris import calibration
from kiris.convert import CHANNEL_NAMES, IDENTITY


def doc(run_id: str = "C0_2026-12-11T17-30", gain: float = 1.0) -> dict[str, object]:
    return {
        "kind": "C0",
        "run_id": run_id,
        "channels": list(CHANNEL_NAMES),
        "gain": [gain] * 11 + [1.0],
        "offset_volts": [0.0001] * 11 + [0.0],
        "passed": True,
    }


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    path = calibration.save(doc(gain=1.001), tmp_path)
    assert path == tmp_path / "C0_2026-12-11T17-30.json"
    cal = calibration.load_c0(directory=tmp_path)
    assert cal.gain[0] == 1.001 and cal.gain[11] == 1.0
    assert cal.offset_volts[0] == 0.0001
    assert calibration.load_c0(path) == cal


def test_never_overwritten(tmp_path: Path) -> None:
    path = calibration.save(doc(gain=1.001), tmp_path)
    before = path.read_text()
    with pytest.raises(calibration.CalibrationError):
        calibration.save(doc(gain=1.002), tmp_path)
    assert path.read_text() == before


def test_newest_is_the_default(tmp_path: Path) -> None:
    calibration.save(doc("C0_2026-12-11T17-30", 1.001), tmp_path)
    calibration.save(doc("C0_2026-12-11T17-30-2", 1.002), tmp_path)
    calibration.save(doc("C0_2026-12-11T09-05", 1.003), tmp_path)
    names = [p.stem for p in calibration.c0_files(tmp_path)]
    assert names == ["C0_2026-12-11T09-05", "C0_2026-12-11T17-30", "C0_2026-12-11T17-30-2"]
    assert calibration.load_c0(directory=tmp_path).gain[0] == 1.002


def test_no_calibration_yet(tmp_path: Path) -> None:
    assert calibration.c0_files(tmp_path / "missing") == []
    with pytest.raises(calibration.CalibrationError, match="C0 not run yet"):
        calibration.load_c0(directory=tmp_path)


def test_bad_documents_are_refused(tmp_path: Path) -> None:
    failed = {**doc(), "passed": False}
    with pytest.raises(calibration.CalibrationError, match="passing"):
        calibration.save(failed, tmp_path)
    short = {**doc(), "gain": [1.0] * 11}
    assert calibration.validate(short)
    reordered = {**doc(), "channels": list(reversed(CHANNEL_NAMES))}
    assert calibration.validate(reordered)
    with pytest.raises(calibration.CalibrationError):
        calibration.save({**doc(), "run_id": "E1a_2026-12-11T17-30"}, tmp_path)


def test_file_name_must_match_run_id(tmp_path: Path) -> None:
    path = tmp_path / "C0_2026-12-11T17-31.json"
    path.write_text(json.dumps(doc("C0_2026-12-11T17-30")))
    with pytest.raises(calibration.CalibrationError, match="doesn't match"):
        calibration.read(path)


def test_identity_is_unchanged() -> None:
    assert (
        calibration.to_calibration({**doc(), "gain": [1.0] * 12, "offset_volts": [0.0] * 12})
        == IDENTITY
    )
