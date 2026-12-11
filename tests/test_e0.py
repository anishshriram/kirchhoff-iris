"""Run-folder loading and the E0 jig repeatability analysis (Q7, Q14 E0, roadmap 4.2)."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from kiris import capture, results, runs
from kiris.clock import LOCAL_ZONE
from kiris.experiments import e0
from kiris.instrument import Measurement
from kiris.rawdata import RawDataError, load_jig_run, parse_jig_csv

START = datetime(2026, 12, 11, 14, 0, tzinfo=LOCAL_ZONE)


def write_jig_run(root: Path, takes: list[list[tuple[int, int, int]]], notes: str = "") -> Path:
    """A run folder in the capture format, with a matching serial.log."""
    measurements = [Measurement("JIG", tuple(t), 0, {6: 2500}) for t in takes]
    log: list[str] = []
    when = START
    for t in takes:
        log += [f"{when.isoformat()} > CH 6 2500", f"{when.isoformat()} < OK CH"]
        for codes in t:
            when += timedelta(milliseconds=26)
            log.append(f"{when.isoformat()} < J {codes[0]} {codes[1]} {codes[2]}")
        log.append(f"{when.isoformat()} < END JIG {len(t)} 0")
        when += timedelta(seconds=20)
    meta = {
        "run_id": "E0_2026-12-11T14-00",
        "experiment": "E0",
        "date": START.isoformat(),
        "kiris_git": "29a795f",
        "firmware_git": "d2b8062",
        "placement_version": None,
        "calibration_version": None,
        "boards_present": ["IO", "JIG"],
        "power": "laptop battery",
        "adc": {"gain": "GAIN_ONE", "sps": 128, "n_avg": len(takes[0])},
        "settle_ms": 5,
        "notes": notes,
        "firmware_ver": "VER kirchhoff_iris d2b8062",
        "firmware_matches_repo": True,
        "fake": False,
    }
    files = {"serial.log": "\n".join(log) + "\n", "jig.csv": capture.csv_text(measurements)}
    return runs.write_run(root, meta, files, raw_dir=root / "raw")


def steady_takes(n_takes: int, rounds: int, seed: int = 1) -> list[list[tuple[int, int, int]]]:
    rng = np.random.default_rng(seed)
    takes = []
    for _ in range(n_takes):
        mid = 12100 + rng.normal(0, 1.0)  # take-to-take: reinsertion
        takes.append(
            [
                (24200 + int(rng.normal(0, 3)), int(mid + rng.normal(0, 3)), -13)
                for _ in range(rounds)
            ]
        )
    return takes


def test_load_round_trip(tmp_path: Path) -> None:
    takes = steady_takes(3, 4)
    run = load_jig_run(write_jig_run(tmp_path, takes))
    assert [t.tolist() for t in run.takes] == [[list(c) for c in t] for t in takes]
    assert run.codes == (2500, 2500, 2500)
    assert len(run.times[1]) == 4 and run.times[1][0] > run.times[0][-1]
    assert run.slow == 0


def test_csv_must_match_the_log(tmp_path: Path) -> None:
    folder = write_jig_run(tmp_path, steady_takes(2, 3))
    edited = tmp_path / "copy"
    edited.mkdir()
    for name in ("metadata.json", "serial.log"):
        (edited / name).write_text((folder / name).read_text())
    meta = json.loads((folder / "metadata.json").read_text())
    (edited / "metadata.json").write_text(json.dumps({**meta, "run_id": "E0_2026-12-11T14-00"}))
    csv = (folder / "jig.csv").read_text().replace(",-13\n", ",-12\n", 1)
    (edited / "jig.csv").write_text(csv)
    edited = edited.rename(tmp_path / "E0_2026-12-11T14-00-x")
    with pytest.raises(RawDataError):
        load_jig_run(edited)  # run_id no longer matches, or the codes don't


def test_bad_csv() -> None:
    with pytest.raises(RawDataError):
        parse_jig_csv("take,round,top\n")
    with pytest.raises(RawDataError):
        parse_jig_csv("take,round,code,top,mid,bot\n1,2,2500,1,1,1\n")  # round 1 missing


def test_steady_run_passes(tmp_path: Path) -> None:
    run = load_jig_run(write_jig_run(tmp_path, steady_takes(20, 10)))
    result = e0.analyse(run, 9965.0, 9910.0)
    assert result.passed and result.takes == 20 and result.outliers == []
    assert result.take_to_take_percent < 0.05
    assert result.warnings == []
    assert result.meter is not None
    assert result.meter["jig_ohms"] == pytest.approx(result.ratio * 9965.0)


def test_dip_is_flagged_but_kept(tmp_path: Path) -> None:
    takes = steady_takes(20, 10)
    top, mid, bot = takes[4][2]
    takes[4][2] = (top, int(mid * 0.994), bot)  # a 0.6% dip like the bench saw
    run = load_jig_run(write_jig_run(tmp_path, takes))
    result = e0.analyse(run, None, None)
    (outlier,) = result.outliers
    assert (outlier.take, outlier.round) == (5, 3) and outlier.robust_z < -5
    clean = e0.analyse(
        load_jig_run(write_jig_run(tmp_path / "b", steady_takes(20, 10))), None, None
    )
    assert result.take_to_take_percent > clean.take_to_take_percent  # still counted
    without = result.take_to_take_without_outliers_percent
    assert without is not None and without < result.take_to_take_percent
    assert without == pytest.approx(clean.take_to_take_percent, rel=0.05)  # take 5 has 9 rounds


def test_spread_over_the_limit_fails(tmp_path: Path) -> None:
    takes = steady_takes(20, 5)
    for i, take in enumerate(takes):  # 0.1% steps between takes
        takes[i] = [(t, m + (i % 2) * 12, b) for t, m, b in take]
    result = e0.analyse(load_jig_run(write_jig_run(tmp_path, takes)), None, None)
    assert not result.passed and result.take_to_take_percent > 0.05


def test_warnings_for_short_or_stopped_runs(tmp_path: Path) -> None:
    notes = "[stopped at take 4: FailsafeError: FAILSAFE during JIG 3]"
    result = e0.analyse(
        load_jig_run(write_jig_run(tmp_path, steady_takes(3, 3), notes)), None, None
    )
    assert any("only 3 takes" in w for w in result.warnings)
    assert any("stopped early" in w for w in result.warnings)


def test_meter_values_from_file(tmp_path: Path) -> None:
    file = tmp_path / "e0_meter.json"
    file.write_text(json.dumps({"E0_x": {"gold_ohms": 9965, "meter_ohms": 9910}}))
    assert e0.meter_values("E0_x", None, None, file) == (9965, 9910)
    assert e0.meter_values("E0_x", 9960.0, None, file) == (9960.0, 9910)
    assert e0.meter_values("E0_y", None, None, file) == (None, None)


def test_results_and_figure(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_jig_run(raw, steady_takes(20, 5))
    assert results.main(raw=raw, out=tmp_path / "results") == 0
    folder = tmp_path / "results" / "E0" / "E0_2026-12-11T14-00"
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["passed"] is True
    assert (folder / "e0_ratios.png").is_file()


def test_fake_capture_feeds_the_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")
    argv = ["jig", "5", "--takes", "3", "--experiment", "E0", "--out", str(tmp_path)]
    assert capture.main(argv, pause=lambda n: None) == 0
    (folder,) = tmp_path.iterdir()
    result = e0.analyse(load_jig_run(folder), None, None)
    assert result.ratio == pytest.approx(10_000 / 9965, rel=2e-3)  # the fake's resistors
