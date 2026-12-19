"""`c0 compare`: a new C0 calibration against the pinned one (Q11, DR-17, DR-20)."""

import json
from pathlib import Path

import pytest
from test_c0 import write

from kiris import calibration, paths
from kiris.convert import CHANNEL_NAMES
from kiris.experiments import c0, c0_compare
from kiris.experiments.bench_model import BENCH_FILE, pinned_calibration
from kiris.experiments.c0_compare import Cal, compare
from kiris.fake_firmware import FakeBench

N = len(CHANNEL_NAMES)
FLAT = Cal("old", (1.0,) * N, (0.0,) * N, passed=True)


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def changed(gain: dict[str, float], offset: dict[str, float]) -> Cal:
    g = [1.0 + gain.get(n, 0.0) for n in CHANNEL_NAMES]
    o = [offset.get(n, 0.0) for n in CHANNEL_NAMES]
    return Cal("new", tuple(g), tuple(o), passed=True)


def test_identical_calibrations_show_no_change() -> None:
    result = compare(FLAT, FLAT)
    assert result.gain_change_ppm == [0.0] * N
    assert result.offset_change_mv == [0.0] * N
    assert all(v == 0.0 for row in result.change_at_level_mv for v in row)
    assert result.moved == []
    assert result.chip_gain_change_pct == [0.0, 0.0, 0.0]


def test_known_gain_and_offset_changes_are_reported() -> None:
    new = changed(gain={"x2": 200e-6}, offset={"h3": 0.4e-3, "y1": -0.1e-3})
    result = compare(new, FLAT)
    k_x2, k_h3 = (CHANNEL_NAMES.index(n) for n in ("x2", "h3"))
    assert result.gain_change_ppm[k_x2] == pytest.approx(200)
    assert result.offset_change_mv[k_h3] == pytest.approx(0.4)
    at_25 = result.change_at_level_mv[result.levels_v.index(2.5)]
    assert at_25[k_x2] == pytest.approx(0.5)  # 200 ppm of 2.5 V
    assert at_25[k_h3] == pytest.approx(0.4)
    assert result.moved == ["x2", "h3"]  # y1's 0.1 mV is inside the 0.25 mV residual limit
    assert result.chip_gain_change_pct[0] == pytest.approx(200e-6 / 4 * 100)


def test_ads1_excess_and_a0_dip_read_from_gains() -> None:
    # ADS #1 reads 0.3% high (gain below 1); every A0 reads 0.08% low (gain above 1).
    gain = [1 / 1.003] * 4 + [1.0] * 8
    for a0 in (0, 4, 8):
        gain[a0] *= 1.0008
    cal = Cal("x", tuple(gain), (0.0,) * N, passed=True)
    result = compare(cal, cal)
    assert result.ads1_high_new_pct == pytest.approx(0.3, abs=0.03)
    assert result.a0_low_new_pct == pytest.approx([0.08] * 3)


def test_the_first_pinned_file_shows_ads1_high_and_the_a0_dip() -> None:
    first = c0_compare.from_file(calibration.C0_DIR / "C0_2026-12-11T22-25.json")
    result = compare(first, first)
    assert 0.30 < result.ads1_high_new_pct < 0.34  # DR-17: 0.32%
    assert all(0.06 < v < 0.10 for v in result.a0_low_new_pct)  # 0.08%
    assert result.moved == []


def test_the_repinned_file_shows_ads1_high_and_a_larger_a0_dip() -> None:
    """C0 2026-12-17T13-50, after the E rewire: ADS #1 0.30% high, A0 dip about 0.12%."""
    repinned = c0_compare.from_file(calibration.C0_DIR / "C0_2026-12-17T13-50.json")
    result = compare(repinned, repinned)
    assert 0.28 < result.ads1_high_new_pct < 0.32
    assert all(0.11 < v < 0.13 for v in result.a0_low_new_pct)
    assert result.moved == []


def test_pinned_run_passes_against_its_predecessor() -> None:
    folder = paths.RAW_DIR / pinned_calibration().stem
    run = c0_compare.from_run(folder)
    assert run.passed  # DR-17: ADS #1's gain exemption needs the previous complete run
    assert run.gain == pytest.approx(c0_compare.from_file(pinned_calibration()).gain)


def test_compare_command_writes_results_and_no_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, out = tmp_path / "raw", tmp_path / "results"
    # The pin is a 4-chip (diff4) file since 2026-12-18, so the new run is diff4 too (DR-29).
    folder = write(FakeBench(wiring="c0", adc="diff4", noise_counts=0.3), c0.Plan(rounds=50), raw)
    bench_before = BENCH_FILE.read_text()
    files_before = calibration.c0_files()
    code = c0.main(["compare", str(folder), "--out", str(out)])
    assert code == 0
    written = out / folder.name / f"compare_{pinned_calibration().stem}.json"
    doc = json.loads(written.read_text())
    pinned_gains = calibration.read(pinned_calibration())["gain"]
    assert isinstance(pinned_gains, list)
    assert doc["new"] == folder.name and len(doc["gain_change_ppm"]) == len(pinned_gains)
    assert "against" in capsys.readouterr().out
    assert BENCH_FILE.read_text() == bench_before  # never re-pins (DR-20)
    assert calibration.c0_files() == files_before


def test_compare_against_a_named_file(tmp_path: Path) -> None:
    pinned = pinned_calibration()
    code = c0.main(["compare", str(pinned), "--against", str(pinned), "--out", str(tmp_path)])
    assert code == 0
    doc = json.loads((tmp_path / pinned.stem / f"compare_{pinned.stem}.json").read_text())
    assert doc["moved"] == [] and doc["new_passed"] is True


def test_chip_offset_change_is_flagged_over_one_millivolt() -> None:
    """DR-26: a chip's mean offset change over 1 mV means re-fit and re-pin."""
    ads1 = {n: 0.0069 for n in ("x1", "x2", "x3", "x4")}
    ads2 = {n: 0.0005 for n in ("h1", "h2", "h3", "h4")}
    result = compare(changed({}, {**ads1, **ads2, "ref": 0.005}), FLAT)
    assert result.chip_offset_change_mv == pytest.approx([6.9, 0.5, 0.0])
    assert result.chip_offset_range_mv[0] == pytest.approx([6.9, 6.9])
    assert result.chip_offset_moved == ["ADS #1"]  # ref (A3) is left out of ADS #3
    text = c0_compare.report(result)
    assert "ADS #1 offset +6.90 mV (channels +6.90..+6.90; reads 6.90 mV lower)  OVER 1 mV" in text
    assert "ADS #2 offset +0.50 mV (channels +0.50..+0.50; reads 0.50 mV lower)\n" in text


def test_the_rewire_moved_ads1_and_ads2_offsets() -> None:
    """C0 22-33 (after the E rewire) against 22-25: ADS #1 and #2 read about 3 mV higher."""
    new = c0_compare.from_run(paths.RAW_DIR / "C0_2026-12-15T22-33")
    old = c0_compare.from_file(calibration.C0_DIR / "C0_2026-12-11T22-25.json")
    result = compare(new, old)
    assert result.chip_offset_moved == ["ADS #1", "ADS #2"]
    assert all(-3.5 < v < -2.5 for v in result.chip_offset_change_mv[:2])  # correction down
    assert abs(result.chip_offset_change_mv[2]) < 1.0


def test_compare_refuses_a_diff4_run_against_the_se3_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`c0 run` on the fake answers like the repo's diff4 firmware (DR-29)."""
    raw = tmp_path / "raw"
    assert c0.main(["run", "--out", str(raw)]) == 0
    (folder,) = raw.iterdir()
    assert json.loads((folder / "metadata.json").read_text())["adc"]["mode"] == "diff4"
    se3_pin = paths.DATA_DIR / "calibration" / "C0" / "C0_2026-12-17T18-06.json"
    args = ["compare", str(folder), "--against", str(se3_pin), "--out", str(tmp_path / "res")]
    assert c0.main(args) == 1
    assert "one ADC layout" in capsys.readouterr().err
