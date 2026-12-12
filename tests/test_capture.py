"""The capture command against the fake Uno, and `make smoke` end to end."""

import json
from pathlib import Path

import pytest

from kiris import capture, smoke
from kiris.instrument import FailsafeError, Measurement


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")  # .env must not select the real Uno in tests


def test_jig_capture_writes_every_round(tmp_path: Path) -> None:
    pauses: list[int] = []
    argv = ["jig", "5", "--takes", "3", "--experiment", "E0", "--out", str(tmp_path)]
    assert capture.main(argv, pause=pauses.append) == 0
    assert pauses == [2, 3]  # before every take but the first
    (folder,) = tmp_path.iterdir()
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["fake"] is True and meta["boards_present"] == ["IO", "JIG"]
    assert meta["adc"]["n_avg"] == 5
    rows = (folder / "jig.csv").read_text().splitlines()
    assert rows[0] == "take,round,code,top,mid,bot"
    assert len(rows) == 1 + 3 * 5
    assert rows[1].startswith("1,1,2500,")
    log = (folder / "serial.log").read_text()
    assert log.count("> CH 6 2500") == 3 and log.count("> JIG 5") == 3


def test_meas_capture(tmp_path: Path) -> None:
    argv = ["meas", "2", "--set", "1", "2", "3", "4", "--experiment", "E1", "--out", str(tmp_path)]
    assert capture.main(argv) == 0
    (folder,) = tmp_path.iterdir()
    rows = (folder / "meas.csv").read_text().splitlines()
    assert rows[0].startswith("take,round,set_x1,set_x2,set_x3,set_x4,set_spare,x1,")
    assert rows[1].startswith("1,1,1,2,3,4,2048,") and len(rows) == 3


def test_meas_needs_codes_and_real_uno_needs_power(tmp_path: Path) -> None:
    assert capture.main(["meas", "2", "--experiment", "E1", "--out", str(tmp_path)]) == 2
    argv = ["jig", "1", "--experiment", "E0", "--port", "/dev/none", "--out", str(tmp_path)]
    assert capture.main(argv) == 2  # refused before the port is opened
    assert list(tmp_path.iterdir()) == []


def test_fake_capture_refuses_data_raw() -> None:
    from kiris import paths, runs

    argv = ["jig", "1", "--experiment", "E0", "--out", str(paths.RAW_DIR)]
    before = sorted(paths.RAW_DIR.iterdir())
    with pytest.raises(runs.RunFolderError):
        capture.main(argv)
    assert sorted(paths.RAW_DIR.iterdir()) == before


def test_a_fault_keeps_the_takes_so_far() -> None:
    done = Measurement("JIG", ((24000, 12000, 0),), 0, {6: 2500})
    calls = iter([done, FailsafeError("FAILSAFE during JIG 1")])

    def take() -> Measurement:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    kept, stopped = capture.run_takes(take, 3, pause=lambda n: None)
    assert kept == [done]
    assert stopped is not None and "take 2" in stopped and "FailsafeError" in stopped


def test_summaries() -> None:
    take = Measurement("JIG", ((24000, 12000, 0), (24010, 12010, 10)), 0, {6: 2500})
    summary = capture.summarize(take)
    assert summary.ratio == pytest.approx(1.0)
    assert summary.ratio_sd_percent == pytest.approx(0.0, abs=1e-9)
    assert capture.take_to_take_percent([summary]) is None


def test_smoke_passes(tmp_path: Path) -> None:
    assert smoke.main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "smoke_rms.png").is_file()
    (folder,) = (p for p in tmp_path.iterdir() if p.is_dir())
    assert json.loads((folder / "metadata.json").read_text())["fake"] is True


def test_real_uno_needs_boards(capsys: pytest.CaptureFixture[str]) -> None:
    """Metadata must list the boards actually present; no default on the real Uno."""
    args = ["jig", "20", "--experiment", "Parts", "--power", "charger", "--port", "/dev/none"]
    assert capture.main(args) == 2
    assert "--boards is required" in capsys.readouterr().err
