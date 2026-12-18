"""metadata.json validation and the write-once run folders (AGENTS.md hard rule 1)."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from kiris import protocol, runs
from kiris.clock import LOCAL_ZONE

VERSION = protocol.Version(
    "d2b806276dc9d58611438b03c780d631b55f5154",
    {"gain": "1", "sps": "128", "settle_ms": "5"},
    "VER kirchhoff_iris d2b8062... gain=1 sps=128 settle_ms=5",
)


def good() -> dict[str, object]:
    return {
        "run_id": "E0_2026-12-11T14-03",
        "experiment": "E0",
        "date": "2026-12-11T14:03:00-05:00",
        "kiris_git": "380893f646faa999d79318f5c2c684aca390cf76",
        "firmware_git": "d2b806276dc9d58611438b03c780d631b55f5154",
        "placement_version": None,
        "calibration_version": None,
        "boards_present": ["IO", "JIG"],
        "power": "laptop battery",
        "adc": {"gain": "GAIN_ONE", "sps": 128, "n_avg": 20},
        "settle_ms": 5,
        "notes": "",
        "firmware_ver": VERSION.line,
        "firmware_matches_repo": True,
        "fake": False,
    }


def test_valid_metadata() -> None:
    assert runs.validate(good()) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("run_id", "E0_2026-12-11T14:03"),
        ("run_id", "E1_2026-12-11T14-03"),  # experiment mismatch
        ("experiment", "e0"),
        ("date", "2026-12-11T14:03:00"),  # no UTC offset
        ("date", "yesterday"),
        ("kiris_git", "main"),
        ("firmware_git", "fake"),
        ("placement_version", "abc"),
        ("boards_present", []),
        ("boards_present", ["IO", "L3"]),
        ("power", "battery"),
        ("power", "n/a (fake)"),  # only fake runs
        ("adc", {"gain": "GAIN_ONE", "sps": 128, "n_avg": 0}),
        ("adc", {"gain": "GAIN_ONE", "sps": 128}),
        ("settle_ms", True),  # bool is not an int here
        ("settle_ms", "5"),
        ("fake", "no"),
    ],
)
def test_invalid_metadata(key: str, value: object) -> None:
    meta = good()
    meta[key] = value
    assert runs.validate(meta) != []


def test_missing_field() -> None:
    meta = good()
    del meta["notes"]
    assert "missing notes" in runs.validate(meta)


def test_fake_runs_need_fake_power() -> None:
    meta = {**good(), "fake": True, "power": runs.FAKE_POWER}
    assert runs.validate(meta) == []
    assert runs.validate({**meta, "power": "charger"}) != []


def test_run_id_uses_local_minutes() -> None:
    when = datetime(2027, 1, 15, 14, 3, 59, tzinfo=LOCAL_ZONE)
    assert runs.run_id("E4", when) == "E4_2027-01-15T14-03"


def test_hashes(tmp_path: Path) -> None:
    assert runs.file_hash(tmp_path / "missing.csv") is None
    assert runs.tree_hash(tmp_path / "missing") is None
    (tmp_path / "c0").mkdir()
    (tmp_path / "c0" / "fit.csv").write_text("a")
    first = runs.tree_hash(tmp_path / "c0")
    (tmp_path / "c0" / "fit.csv").write_text("b")
    assert first is not None and runs.tree_hash(tmp_path / "c0") not in (None, first)


def test_adc_settings_from_ver() -> None:
    # No adc key in VER: the 3-chip single-ended firmware (DR-29).
    assert runs.adc_settings(VERSION, 4) == {
        "gain": "GAIN_ONE",
        "sps": 128,
        "n_avg": 4,
        "mode": "se3",
    }


def test_build_metadata_is_valid() -> None:
    meta = runs.build_metadata(
        experiment="E0",
        when=datetime(2026, 12, 11, 14, 3, tzinfo=LOCAL_ZONE),
        version=VERSION,
        boards=["IO", "JIG"],
        power="charger",
        n_avg=20,
        notes="",
        fake=False,
    )
    assert runs.validate(meta) == []
    assert meta["date"] == "2026-12-11T14:03:00-05:00"
    assert meta["firmware_ver"] == VERSION.line


def test_write_run_creates_a_new_folder_each_time(tmp_path: Path) -> None:
    first = runs.write_run(tmp_path, good(), {"serial.log": "x\n"}, raw_dir=tmp_path / "raw")
    second = runs.write_run(tmp_path, good(), {"serial.log": "y\n"}, raw_dir=tmp_path / "raw")
    assert first.name == "E0_2026-12-11T14-03"
    assert second.name == "E0_2026-12-11T14-03-2"
    assert (first / "serial.log").read_text() == "x\n"  # never overwritten
    stored = json.loads((second / "metadata.json").read_text())
    assert stored["run_id"] == second.name
    assert runs.validate(stored) == []


def test_write_run_refuses_bad_metadata_before_writing(tmp_path: Path) -> None:
    with pytest.raises(runs.MetadataError):
        runs.write_run(tmp_path, {**good(), "power": "?"}, {}, raw_dir=tmp_path / "raw")
    assert list(tmp_path.iterdir()) == []


def test_fake_runs_never_go_into_raw(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    fake = {**good(), "fake": True, "power": runs.FAKE_POWER}
    with pytest.raises(runs.RunFolderError):
        runs.write_run(raw, fake, {}, raw_dir=raw)
    with pytest.raises(runs.RunFolderError):
        runs.write_run(raw / "sub", fake, {}, raw_dir=raw)
    assert not raw.exists()


def test_metadata_json_cannot_be_passed_as_a_file(tmp_path: Path) -> None:
    with pytest.raises(runs.RunFolderError):
        runs.write_run(tmp_path, good(), {"metadata.json": "{}"}, raw_dir=tmp_path / "raw")


def test_stopped_early_matches_every_stop_note() -> None:
    assert runs.stopped_early({"notes": "x [stopped at take 5: interrupted by the operator]"})
    assert runs.stopped_early({"notes": "[stopped after 58 MEAS and 0 JIG takes: operator]"})
    assert not runs.stopped_early({"notes": "all fine"})
