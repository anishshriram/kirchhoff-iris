"""E1a: DAC sweep acquisition, line fits, clipping, the mains check, and MEAS run loading."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from kiris import protocol, results, runs
from kiris.clock import local_now
from kiris.experiments import e1a, e1a_analysis, e1a_report
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument
from kiris.rawdata import RawDataError, load_meas_run

SMALL = e1a.Plan(
    sweep=(0, 500, 1000, 1240, 1500, 2000, 2500, 2890, 3000, 3300),
    fine=(1240, 1500, 2000, 2500, 2890),
    rounds=5,
    hold_rounds=60,
)


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def run_folder(tmp_path: Path) -> Path:
    assert e1a.main(["--out", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    return folder


def analysed(
    bench: FakeBench, plan: e1a.Plan = SMALL, root: Path | None = None
) -> e1a_analysis.E1aResult:
    """Acquire with the fake, write a real run folder, load it back and analyse it."""
    root = root or Path(tempfile.mkdtemp())
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    version = instrument.version()
    meas, jig, stopped = e1a.acquire(instrument, plan)
    assert stopped is None
    meta = runs.build_metadata(
        experiment="E1a",
        when=local_now(),
        version=version,
        boards=["IO", "JIG"],
        power=runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes="",
        fake=True,
    )
    folder = runs.write_run(root, meta, e1a.run_files(instrument, plan, meas, jig))
    return e1a_analysis.analyse(*e1a_analysis.load(folder))


def test_plan_round_trip_and_sweep() -> None:
    plan = e1a.Plan()
    assert plan.sweep[0] == 0 and plan.sweep[-1] == 3300  # owner: capped at about 3,300
    assert set(e1a.FINE) <= set(plan.sweep) and plan.hold_take == len(plan.sweep) + 1
    assert e1a.Plan.from_json(plan.to_json()) == plan


def test_alias() -> None:
    assert e1a_analysis.alias(60.0, 0.0286) == pytest.approx(0.284, abs=1e-3)  # E0's round
    assert e1a_analysis.alias(120.0, 0.0286) == pytest.approx(0.432, abs=1e-3)
    assert e1a_analysis.alias(60.0, 0.035) == pytest.approx(0.1)


def test_fit_recovers_dac_gain_and_offset() -> None:
    bench = FakeBench(
        wiring="e1a",
        noise_counts=1.0,
        dac_gain=(1.0, 1.005, 0.993, 1.0, 1.01),
        dac_offset_volts=(0.0, 0.002, -0.003, 0.0, 0.0),
    )
    result = analysed(bench)
    x2, x3 = result.dacs[1], result.dacs[2]
    assert x2.vcc_implied == pytest.approx(4.96 * 1.005, rel=2e-4)
    assert x2.intercept_mv == pytest.approx(2.0, abs=0.3)
    assert x3.vcc_implied == pytest.approx(4.96 * 0.993, rel=2e-4)
    assert x3.intercept_mv == pytest.approx(-3.0, abs=0.3)
    assert all(d.fine_max_steps < 1 for d in result.dacs)
    assert [d.mux_channel for d in result.dacs] == [0, 1, 4, 5, 6]  # DR-11


def test_clipped_points_are_listed_not_fitted() -> None:
    bench = FakeBench(wiring="e1a", vcc=5.0, dac_gain=(1.03, 1.0, 1.0, 1.0, 1.0))
    result = analysed(bench)
    assert result.dacs[0].clipped_codes == [3300]  # 4.15 V > 4.096 V
    assert 3300 not in [p[0] for p in result.dacs[0].points]
    assert result.dacs[1].clipped_codes == []
    assert any("x1: clipped" in w for w in result.warnings)


def test_mains_check_finds_the_alias() -> None:
    plan = e1a.Plan(sweep=SMALL.sweep, fine=SMALL.fine, rounds=3, hold_rounds=200)
    result = analysed(FakeBench(wiring="e1a", ripple=5e-4, noise_counts=1.0), plan)
    m = result.mains
    assert m.round_ms == pytest.approx(35.0)
    expected = m.alias_cycles_per_round["60 Hz"]
    assert all(p == pytest.approx(expected, abs=0.006) for p in m.peak_cycles_per_round)
    # 0.05% of ~2.48 V is 1.24 mV peak, 0.88 mV RMS, plus 1 count (0.125 mV) of noise
    assert all(0.8 < v < 1.0 for v in m.sd_mv)
    assert all(after < 0.4 for after in m.after_avg_mv["N=20"])  # 20 rounds = 2 full cycles


def test_incomplete_run_is_refused(tmp_path: Path) -> None:
    instrument = FakeInstrument(FakeBench(wiring="e1a", error_after_rounds=2))
    instrument.wait_ready()
    version = instrument.version()
    meas, jig, stopped = e1a.acquire(instrument, SMALL)
    assert stopped is not None and meas == [] and jig == []
    meta = runs.build_metadata(
        experiment="E1a",
        when=local_now(),
        version=version,
        boards=["IO", "JIG"],
        power=runs.FAKE_POWER,
        n_avg=SMALL.rounds,
        notes=f"[{stopped}]",
        fake=True,
    )
    folder = runs.write_run(tmp_path, meta, e1a.run_files(instrument, SMALL, meas, jig))
    with pytest.raises((ValueError, OSError)):
        e1a_analysis.analyse(*e1a_analysis.load(folder))  # no meas.csv: refused, not guessed


def test_full_run_folder_and_make_results(tmp_path: Path) -> None:
    folder = run_folder(tmp_path / "raw")
    meas = load_meas_run(folder)
    assert meas.settings[0] == (0, 0, 0, 0, 2048)  # x1-x4 at 0, spare untouched
    assert json.loads((folder / "plan.json").read_text())["hold_code"] == 2048
    assert results.main(raw=tmp_path / "raw", out=tmp_path / "results") == 0
    out = tmp_path / "results" / "E1a" / folder.name
    assert (out / "e1a.png").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["dacs"]) == 5 and summary["calibration_version"] is None
    assert "spare" in e1a_report.report(e1a_analysis.analyse(*e1a_analysis.load(folder)))


def test_meas_csv_must_match_the_log(tmp_path: Path) -> None:
    folder = run_folder(tmp_path)
    copy = tmp_path / "copy" / folder.name
    copy.mkdir(parents=True)
    for name in ("metadata.json", "serial.log", "plan.json", "jig.csv"):
        (copy / name).write_text((folder / name).read_text())
    rows = (folder / "meas.csv").read_text().splitlines()
    rows[1] = rows[1][:-1] + ("1" if rows[1][-1] != "1" else "2")
    (copy / "meas.csv").write_text("\n".join(rows) + "\n")
    with pytest.raises(RawDataError):
        load_meas_run(copy)


def test_meas_spare_and_c0_wiring() -> None:
    instrument = FakeInstrument(FakeBench(wiring="c0", noise_counts=0.0, vcc=5.0))
    instrument.wait_ready()
    m = instrument.meas_spare(2, 2000)
    assert instrument.firmware.received == ["CH 6 2000", "MEAS 2"]
    expected = round(5.0 * 2000 / 4096 / 125e-6)
    assert all(c == expected for row in m.rounds for c in row)  # all 12 inputs on the spare
    assert m.dac[protocol.SPARE_MUX_CHANNEL] == 2000


def test_harness_rules() -> None:
    with pytest.raises(ValueError):
        FakeBench(wiring="e1a", boards=frozenset({"IO", "L1"}))
    with pytest.raises(ValueError):
        FakeBench(dac_gain=(1.0,) * 4)
    assert np.isclose(FakeBench().ripple, 0.0)


def test_stopped_run_is_skipped_by_make_results(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    run_folder(raw)
    instrument = FakeInstrument(FakeBench(wiring="e1a", error_after_rounds=2))
    instrument.wait_ready()
    version = instrument.version()
    meas, jig, stopped = e1a.acquire(instrument, SMALL)
    meta = runs.build_metadata(
        experiment="E1a",
        when=local_now(),
        version=version,
        boards=["IO", "JIG"],
        power=runs.FAKE_POWER,
        n_avg=SMALL.rounds,
        notes=f"[{stopped}]",
        fake=True,
    )
    runs.write_run(raw, meta, e1a.run_files(instrument, SMALL, meas, jig))
    assert results.main(raw=raw, out=tmp_path / "results") == 0  # skipped, not a failure
    assert len(list((tmp_path / "results" / "E1a").iterdir())) == 1


def test_boards_option_is_recorded(tmp_path: Path) -> None:
    assert e1a.main(["--out", str(tmp_path), "--boards", "IO", "JIG", "BENCH"]) == 0
    (folder,) = tmp_path.iterdir()
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["boards_present"] == ["IO", "JIG", "BENCH"]


def test_real_uno_needs_boards(capsys: pytest.CaptureFixture[str]) -> None:
    assert e1a.main(["--power", "charger", "--port", "/dev/none"]) == 2
    assert "--boards is required" in capsys.readouterr().err


def test_round_period_ignores_one_late_line() -> None:
    times = np.concatenate([[0.0], 0.063 + 0.05 * np.arange(1, 200)])  # first gap 113 ms
    hold = np.zeros((200, 12), dtype=np.int64)
    check = e1a_analysis.mains_check(hold, times)
    assert check.round_ms == pytest.approx(50.0)
