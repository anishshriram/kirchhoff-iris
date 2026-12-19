"""C0 acquisition and analysis against the fake bench (Q11, roadmap 3.6)."""

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from kiris import calibration, results, runs
from kiris.clock import local_now
from kiris.convert import REF_INDEX, calibrated_volts
from kiris.experiments import c0, c0_analysis, c0_holds, c0_report
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument
from kiris.rawdata import IncompleteRunError, load_meas_run

SMALL = c0.Plan(levels=(822, 1440, 2058, 2677, 3295), settle_rounds=2, rounds=10, hold_rounds=120)
QUIET = FakeBench(wiring="c0", noise_counts=0.3)


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


@pytest.fixture(autouse=True)
def no_live_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs written to tmp folders aren't compared with the repo's live pin (bench.json).

    Tests of the pinned check supply their own pin.
    """
    monkeypatch.setattr(c0_report, "pinned_for", lambda folder: None)


def write(bench: FakeBench, plan: c0.Plan, root: Path, *, fake: bool = True) -> Path:
    """Acquire with the fake and write a run folder (fake=False: as if from the bench)."""
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    version = instrument.version()
    meas, jig, stopped = c0.acquire(instrument, plan)
    meta = runs.build_metadata(
        experiment="C0",
        when=local_now(),
        version=version,
        boards=["IO"],
        power=runs.FAKE_POWER if fake else "laptop battery",
        n_avg=plan.rounds,
        notes=f"[{stopped}]" if stopped else "",
        fake=fake,
    )
    return runs.write_run(root, meta, c0.run_files(instrument, plan, meas, jig))


def analysed(bench: FakeBench, plan: c0.Plan = SMALL) -> c0_analysis.C0Result:
    folder = write(bench, plan, Path(tempfile.mkdtemp()))
    return c0_analysis.analyse(*c0_analysis.load(folder))


def test_plan_sequence_and_round_trip() -> None:
    plan = c0.Plan()
    assert plan.sequence == c0.LEVEL_CODES + c0.LEVEL_CODES[::-1]
    assert plan.hold_take == 37 and plan.rounds == 850 and plan.settle_rounds == 5
    assert plan.hold_rounds == 200
    assert c0.Plan.from_json(plan.to_json()) == plan
    assert max(plan.levels) * 4.97 / 4096 < 4.096  # under the GAIN_ONE ceiling (Q10)


def test_takes_alternate_settle_and_fit(tmp_path: Path) -> None:
    folder = write(QUIET, SMALL, tmp_path)
    meas = load_meas_run(folder)
    sizes = [len(t) for t in meas.takes]
    assert sizes == [2, 10] * len(SMALL.sequence) + [120]
    assert [s[4] for s in meas.settings[1::2]][: len(SMALL.sequence)] == list(SMALL.sequence)


def test_fit_recovers_channel_gains_and_offsets() -> None:
    gains = (1.001, 0.999, 1.0005, 1.0, 0.9995, 1.0008, 1.0, 0.9992, 1.0003, 0.9997, 1.0, 1.0)
    offsets = (8.0, -4.0, 0, 2, 0, -6, 3, 0, 1, 0, -2, 0)  # counts
    result = analysed(dataclasses.replace(QUIET, adc_gain=gains, adc_offset_counts=offsets))
    # calibration maps each channel onto A3: gain_k = 1 / adc_gain_k for an ideal A3
    assert np.allclose(result.gain, 1 / np.array(gains), atol=3e-5)
    assert np.allclose(np.array(result.offset_volts) * 1e3, -np.array(offsets) * 0.125, atol=0.06)
    assert result.gain[REF_INDEX] == 1.0 and result.offset_volts[REF_INDEX] == 0.0
    assert max(result.max_residual_mv) < c0_analysis.RESIDUAL_LIMIT_MV
    assert result.chip_pass and result.passed


def test_calibrated_channels_agree_with_a3() -> None:
    gains = (1.0006, 1.0002, 1.0004, 1.0) + (0.9996, 0.9998, 1.0, 0.9994) + (1.0,) * 4
    result = analysed(dataclasses.replace(QUIET, adc_gain=gains))
    assert result.passed
    cal = calibration.to_calibration(calibration_doc(result))
    raw = np.array([[round(3.0 / 125e-6 * g) for g in gains]])
    volts = calibrated_volts(raw, cal)
    assert np.allclose(volts, volts[0, REF_INDEX], atol=2e-4)


def calibration_doc(result: c0_analysis.C0Result) -> dict[str, object]:
    return c0_analysis.calibration_doc(result, "abc1234", "2026-12-11T17:00:00-05:00")


def test_chip_gain_spread_fails_over_the_limit() -> None:
    gains = (1.0,) * 4 + (1.002,) * 4 + (1.0,) * 4  # chip 2 off by 0.2%
    result = analysed(dataclasses.replace(QUIET, adc_gain=gains))
    assert result.chip_spread_pct == pytest.approx(0.2, abs=0.01)
    assert not result.chip_pass and not result.passed
    assert all(result.residual_pass)


def test_bent_channel_fails_the_residual_check() -> None:
    ref = np.linspace(1.0, 4.0, 9)
    means = np.tile(ref[:, None], (1, 12))
    means[:, 5] += 0.6e-3 * np.sin(np.pi * (ref - 1.0) / 3.0)  # 0.6 mV bow on h2
    _gain, _offset, residual = c0_analysis.fit_channels(means)
    worst = np.abs(residual).max(axis=0)
    assert worst[5] > c0_analysis.RESIDUAL_LIMIT_MV
    assert np.all(np.delete(worst, 5) < 1e-9)


def test_channel_off_the_harness_is_flagged() -> None:
    gains = (1.0,) * 6 + (0.5,) + (1.0,) * 5
    result = analysed(dataclasses.replace(QUIET, adc_gain=gains))
    assert any("h3" in w and "harness" in w for w in result.warnings)
    assert not result.passed


def test_settle_takes_are_not_fitted(tmp_path: Path) -> None:
    folder = write(QUIET, SMALL, tmp_path)
    meas, jig, plan = c0_analysis.load(folder)
    base = c0_analysis.analyse(meas, jig, plan)
    takes = list(meas.takes)
    for i in range(0, plan.hold_take - 1, 2):
        takes[i] = takes[i] + 400  # 50 mV on every settle round
    bumped = c0_analysis.analyse(dataclasses.replace(meas, takes=tuple(takes)), jig, plan)
    assert bumped.gain == base.gain and bumped.offset_volts == base.offset_volts
    assert bumped.settle_shift_mv == pytest.approx(base.settle_shift_mv, abs=1e-9)


def test_up_down_and_holds_find_the_tone() -> None:
    bench = dataclasses.replace(QUIET, ripple=3e-4, ripple_hz=91.65)
    result = analysed(bench, dataclasses.replace(SMALL, hold_rounds=200))
    assert len(result.up_down_mv) == len(SMALL.levels)
    assert [h.kind for h in result.holds] == ["MEAS", "JIG"]
    assert result.tone_hz[0][0] == pytest.approx(91.65, abs=0.05)
    assert c0_holds.alias(np.array([60.0]), 0.0525)[0] == pytest.approx(0.15)


def test_stopped_run_is_refused_and_skipped(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    folder = write(dataclasses.replace(QUIET, error_after_rounds=30), SMALL, raw)
    with pytest.raises(IncompleteRunError):
        c0_analysis.load(folder)
    assert results.main(raw=raw, out=tmp_path / "results") == 0


def test_make_results_and_report(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    folder = write(QUIET, SMALL, raw)
    assert results.main(raw=raw, out=tmp_path / "results") == 0
    out = tmp_path / "results" / "C0" / folder.name
    assert (out / "c0.png").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["gain"]) == 12 and summary["passed"] is True
    assert "chip gains" in c0_report.report(c0_analysis.analyse(*c0_analysis.load(folder)))


def test_fit_command_writes_once_for_a_real_passing_run(tmp_path: Path) -> None:
    folder = write(QUIET, SMALL, tmp_path / "raw", fake=False)
    cal_dir = tmp_path / "cal"
    assert c0.main(["fit", str(folder), "--dir", str(cal_dir)]) == 0
    (path,) = cal_dir.iterdir()
    assert path.name == f"{folder.name}.json"
    first = path.read_text()
    assert c0.main(["fit", str(folder), "--dir", str(cal_dir)]) == 1  # never overwritten
    assert path.read_text() == first
    result = c0_analysis.analyse(*c0_analysis.load(folder))
    note = c0_report.check_calibration(result, cal_dir)
    assert note is not None and "matches" in note


def test_fit_command_refuses_fake_and_failing_runs(tmp_path: Path) -> None:
    cal_dir = tmp_path / "cal"
    fake = write(QUIET, SMALL, tmp_path / "fake")
    assert c0.main(["fit", str(fake), "--dir", str(cal_dir)]) == 1
    gains = (1.0,) * 4 + (1.002,) * 4 + (1.0,) * 4
    failing = write(dataclasses.replace(QUIET, adc_gain=gains), SMALL, tmp_path / "raw", fake=False)
    assert c0.main(["fit", str(failing), "--dir", str(cal_dir)]) == 1
    assert not cal_dir.exists()


def test_run_command_writes_a_fake_run(tmp_path: Path) -> None:
    assert c0.main(["run", "--out", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.startswith("C0_")
    assert json.loads((folder / "metadata.json").read_text())["fake"] is True


ADS1_HIGH = (1.003,) * 4 + (1.0,) * 8  # ADS #1 reads 0.3% high, as on the bench (DR-17)


def two_runs(root: Path, second: tuple[float, ...] = ADS1_HIGH) -> Path:
    """A first and a second real-looking C0 run in one folder; returns the second."""
    write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, root, fake=False)
    return write(dataclasses.replace(QUIET, adc_gain=second, seed=1), SMALL, root, fake=False)


def test_dr17_passes_a_stable_ads1_gain(tmp_path: Path) -> None:
    second = two_runs(tmp_path)
    result = c0_report.run(second, tmp_path / "results")
    assert not result.chip_pass and result.chip_spread_pct > 0.15
    assert result.chip_rule.rule == "DR-17" and result.passed
    assert result.chip_rule.reference_run not in (None, second.name)
    assert result.chip_rule.change_pct is not None
    assert max(abs(c) for c in result.chip_rule.change_pct) < c0_analysis.STABILITY_LIMIT_PCT
    assert "DR-17" in c0_report.report(result)


def test_dr17_needs_a_previous_run(tmp_path: Path) -> None:
    only = write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, tmp_path, fake=False)
    result = c0_report.run(only, tmp_path / "results")
    assert result.chip_rule.rule is None and not result.passed
    assert "second run" in result.chip_rule.reason


def test_dr17_fails_when_a_chip_gain_moved(tmp_path: Path) -> None:
    moved = (1.003,) * 4 + (1.0003,) * 4 + (1.0,) * 4  # ADS #2 moves 0.03%
    result = c0_report.run(two_runs(tmp_path, moved), tmp_path / "results")
    assert result.chip_rule.rule is None and not result.passed
    assert "moved" in result.chip_rule.reason


def test_dr17_still_holds_ads2_and_ads3_to_the_limit(tmp_path: Path) -> None:
    both = (1.003,) * 4 + (1.002,) * 4 + (1.0,) * 4  # ADS #2 vs #3 0.2%
    write(dataclasses.replace(QUIET, adc_gain=both), SMALL, tmp_path, fake=False)
    second = write(dataclasses.replace(QUIET, adc_gain=both, seed=1), SMALL, tmp_path, fake=False)
    result = c0_report.run(second, tmp_path / "results")
    assert result.chip_rule.rule is None and "ADS #2 and #3" in result.chip_rule.reason


def test_dr17_ignores_fake_and_stopped_runs(tmp_path: Path) -> None:
    write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, tmp_path)  # fake
    write(dataclasses.replace(QUIET, error_after_rounds=30), SMALL, tmp_path, fake=False)
    real = write(dataclasses.replace(QUIET, adc_gain=ADS1_HIGH), SMALL, tmp_path, fake=False)
    assert c0_report.reference_for(real) is None


def test_fit_command_records_the_dr17_rule(tmp_path: Path) -> None:
    second = two_runs(tmp_path / "raw")
    cal_dir = tmp_path / "cal"
    assert c0.main(["fit", str(second), "--dir", str(cal_dir)]) == 0
    doc = json.loads((cal_dir / f"{second.name}.json").read_text())
    assert doc["chip_rule"] == "DR-17" and doc["reference_run"] is not None
    assert doc["criteria"]["dr17_stability_pct"] == 0.02
    assert len(doc["chip_gain_change_pct"]) == 3


def test_real_uno_needs_boards(capsys: pytest.CaptureFixture[str]) -> None:
    """Run 22-25 recorded only IO because --boards defaulted; the real Uno now needs it."""
    assert c0.main(["run", "--power", "charger", "--port", "/dev/none"]) == 2
    assert "--boards is required" in capsys.readouterr().err
