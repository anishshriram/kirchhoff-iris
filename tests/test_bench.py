"""BENCH sweep: acquisition, the measured-parts model and the analysis (roadmap 5.2)."""

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

from kiris import capture, paths, runs
from kiris.clock import local_now
from kiris.convert import IDENTITY
from kiris.experiments import bench, bench_analysis, bench_model, bench_report
from kiris.experiments.bench_model import BenchModel, BenchModelError, Part
from kiris.fake_firmware import FakeBench
from kiris.fake_neuron import BenchNeuron
from kiris.instrument import FakeInstrument
from kiris.rawdata import IncompleteRunError

NEURON = BenchNeuron(rf=10_022.0, weights=(9_960.0, 10_000.0, 10_009.0), vos=3.3e-3)
BENCH = FakeBench(boards=frozenset({"IO", "JIG", "BENCH"}), wiring="bench", neuron=NEURON)
SMALL = bench.Plan(swept="x1", coarse=(1240, 2890, 50), fine=(1980, 2060, 10), rounds=10)
GOLD = 9_965.0


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def model_of(neuron: BenchNeuron, scale: float = GOLD) -> BenchModel:
    """The model a perfect jig would give: every part as R / R_gold."""
    rf = Part("BENCH.h1.rf", "Parts_rf", neuron.rf / scale, 0.0)
    w = tuple(
        Part(pid, f"Parts_{i}", r / scale, 0.0)
        for i, (pid, r) in enumerate(zip(bench_model.WEIGHT_IDS, neuron.weights, strict=True))
    )
    return BenchModel(rf=rf, weights=(w[0], w[1], w[2]), vos=neuron.vos, vos_run="C1_x")


def write(fake: FakeBench, plan: bench.Plan, root: Path) -> Path:
    instrument = FakeInstrument(fake)
    instrument.wait_ready()
    version = instrument.version()
    takes, stopped = bench.acquire(instrument, plan)
    meta = runs.build_metadata(
        experiment=bench.EXPERIMENT,
        when=local_now(),
        version=version,
        boards=sorted(fake.boards),
        power=runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes=f"sweep {plan.swept}" + (f" [{stopped}]" if stopped else ""),
        fake=True,
    )
    return runs.write_run(root, meta, bench.run_files(instrument, plan, takes))


def analysed(fake: FakeBench, plan: bench.Plan, root: Path) -> bench_analysis.BenchResult:
    folder = write(fake, plan, root)
    return bench_analysis.analyse(
        *bench_analysis.load(folder), model_of(fake.neuron), IDENTITY, "id"
    )


def test_plan_codes_sequence_and_settings() -> None:
    plan = bench.Plan(swept="x2")
    assert plan.codes == tuple(sorted(set(plan.codes)))
    assert {1240, 2890, 1950, 2005, 2100} <= set(plan.codes)
    assert plan.sequence == plan.codes + plan.codes[::-1]
    assert plan.setting(1500) == (2048, 1500, 2048, 2048)
    assert bench.Plan.fitted_take(0) == 3  # take 1 is the hold, take 2 the first settle
    with pytest.raises(ValueError):
        bench.Plan(swept="x4")


def test_plan_json_round_trip_and_channel_map() -> None:
    plan = bench.Plan(swept="x3")
    text = plan.to_json()
    assert bench.Plan.from_json(text) == plan
    assert json.loads(text)["channels"] == {
        "x1": 0, "x2": 1, "x3": 2, "h": 4, "div": 5, "out": 7, "ref": 11
    }  # fmt: skip
    doc = json.loads(text)
    doc["channels"]["out"] = 6
    with pytest.raises(ValueError, match="channels"):
        bench.Plan.from_json(json.dumps(doc))


def test_takes_are_hold_then_settle_and_fit(tmp_path: Path) -> None:
    folder = write(BENCH, SMALL, tmp_path)
    run, plan = bench_analysis.load(folder)
    assert len(run.takes) == 1 + 2 * len(plan.sequence)
    assert len(run.takes[0]) == SMALL.hold_rounds
    assert len(run.takes[1]) == SMALL.settle_rounds and len(run.takes[2]) == SMALL.rounds
    assert run.settings[2][:4] == plan.setting(plan.sequence[0])
    assert run.settings[-1][:4] == plan.setting(plan.sequence[-1])


@pytest.mark.parametrize("swept", bench.INPUTS)
def test_fake_neuron_is_recovered(tmp_path: Path, swept: str) -> None:
    result = analysed(BENCH, dataclasses.replace(SMALL, swept=swept), tmp_path)
    assert result.slope_ok and abs(result.slope_error_pct or 1) < 0.1  # noise: few on points
    assert result.model_slope == pytest.approx(-NEURON.rf / NEURON.weights[int(swept[1]) - 1])
    assert result.off_level_mv == pytest.approx(3.3, abs=0.3)
    assert abs(result.kink_diff_mv or 99) < 1.0 and result.kink_ok
    assert result.out_off_ok
    assert result.rms_mv < 1.0 and not result.clipped and not result.warnings
    assert result.off_ok and abs(result.off_diff_mv or 99) < 0.3
    assert (
        result.knee is not None and result.knee.peak_mv < 2.5
    )  # sharp kink: the largest noise value


def test_model_finds_a_wrong_part(tmp_path: Path) -> None:
    """Rf 0.5% off in the circuit: the slope check fails and the kink is unchanged."""
    built = dataclasses.replace(BENCH, neuron=dataclasses.replace(NEURON, rf=NEURON.rf * 1.005))
    # DR-31: the corrected fit also carries the fake's ADC noise on the unswept inputs,
    # so 40 rounds a point keep the slope's scatter (~0.03%) inside the 0.05% check.
    folder = write(built, dataclasses.replace(SMALL, rounds=40), tmp_path)
    result = bench_analysis.analyse(*bench_analysis.load(folder), model_of(NEURON), IDENTITY, "id")
    assert result.slope_error_pct == pytest.approx(0.5, abs=0.05) and not result.slope_ok
    assert abs(result.kink_diff_mv or 99) < 1.0


def test_clipped_readings_are_listed_not_fitted(tmp_path: Path) -> None:
    gain = [1.0] * 12
    gain[7] = 1.3  # the op-amp output reads past 4.096 V on the low codes
    gain[4] = 1.25  # and so does h at the lowest codes
    result = analysed(dataclasses.replace(BENCH, adc_gain=tuple(gain)), SMALL, tmp_path)
    low = [p for p in result.points if p.code == 1240]
    assert all(p.clipped and p.out is None for p in low)
    assert 1240 in result.clipped
    assert any(p.out is None and not p.clipped for p in result.points)  # out-only clip
    assert result.slope is not None


def test_model_needs_only_ratios() -> None:
    """R_gold cancels: scaling every part changes nothing."""
    x = np.array([[-0.5, 0.01, 0.02], [0.3, 0.0, 0.0]])
    a, b = model_of(NEURON, GOLD), model_of(NEURON, 1.0)
    assert np.allclose(a.h(x), b.h(x)) and a.kink(0, x[0]) == pytest.approx(b.kink(0, x[0]))
    assert a.h_off == pytest.approx(NEURON.vos)


def test_kink_is_where_v_lin_meets_h_off() -> None:
    model = model_of(NEURON)
    others = np.array([0.0, 0.015, 0.024])
    x = others.copy()
    x[0] = model.kink(0, others)
    assert model.v_lin(x)[0] == pytest.approx(model.h_off, abs=1e-12)


def jig_run(root: Path, notes: str, r_test: float, experiment: str = "Parts") -> Path:
    args = ["jig", "20", "--takes", "3", "--experiment", experiment, "--notes", notes]
    assert capture.main([*args, "--out", str(root)], pause=lambda _n: None) == 0
    return sorted(root.glob(f"{experiment}_*"))[-1]


def vos_run(root: Path, vos: float) -> Path:
    """A C1-style run: weights so large that the neuron is a follower, h = Vos."""
    follower = BenchNeuron(rf=10_000.0, weights=(1e15, 1e15, 1e15), vos=vos)
    fake = dataclasses.replace(BENCH, neuron=follower)
    instrument = FakeInstrument(fake)
    instrument.wait_ready()
    version = instrument.version()
    take = instrument.meas(200, (2048, 2048, 2048, 2048))
    meta = runs.build_metadata(
        experiment="C1",
        when=local_now(),
        version=version,
        boards=["IO", "JIG", "BENCH"],
        power=runs.FAKE_POWER,
        n_avg=200,
        notes="",
        fake=True,
    )
    files = {"meas.csv": capture.csv_text([take])}
    files["serial.log"] = "\n".join(line.format() for line in instrument.log) + "\n"
    return runs.write_run(root, meta, files)


def bench_file(root: Path, parts: dict[str, str], vos: str) -> Path:
    path = root / "bench.json"
    path.write_text(json.dumps({"parts": parts, "vos": {"run": vos, "node": "h1"}}))
    return path


def test_model_loads_parts_and_vos_from_raw_runs(tmp_path: Path) -> None:
    ids = [bench_model.RF_ID, *bench_model.WEIGHT_IDS]
    parts = {pid: jig_run(tmp_path, f"{pid}; test", 10_000.0).name for pid in ids}
    vos = vos_run(tmp_path, 4e-3).name
    model = bench_model.load(IDENTITY, bench_file(tmp_path, parts, vos), raw=tmp_path)
    expected = 10_000.0 / 9_965.0  # the fake jig's R_test / R_gold
    assert model.rf.ratio == pytest.approx(expected, rel=2e-4)
    assert [w.run_id for w in model.weights] == [parts[pid] for pid in bench_model.WEIGHT_IDS]
    assert model.vos == pytest.approx(4e-3, abs=2e-4)


def test_model_refuses_missing_or_mislabelled_runs(tmp_path: Path) -> None:
    rf = jig_run(tmp_path, "BENCH.h1.rf; test", 10_000.0).name
    vos = vos_run(tmp_path, 1e-3).name
    with pytest.raises(BenchModelError, match="no run for"):
        bench_model.load(IDENTITY, bench_file(tmp_path, {bench_model.RF_ID: rf}, vos), tmp_path)
    parts = {pid: rf for pid in [bench_model.RF_ID, *bench_model.WEIGHT_IDS]}
    with pytest.raises(BenchModelError, match=re.escape("notes do not start with BENCH.h1.x1")):
        bench_model.load(IDENTITY, bench_file(tmp_path, parts, vos), tmp_path)
    parts[bench_model.WEIGHT_IDS[0]] = "Parts_2026-01-01T00-00"
    with pytest.raises(BenchModelError, match="not in"):
        bench_model.load(IDENTITY, bench_file(tmp_path, parts, vos), tmp_path)
    with pytest.raises(BenchModelError, match="is missing"):
        bench_model.load(IDENTITY, tmp_path / "none.json", tmp_path)


def test_model_refuses_a_run_of_the_wrong_kind(tmp_path: Path) -> None:
    folder = jig_run(tmp_path, "BENCH.h1.rf; test", 10_000.0, experiment="E0")
    with pytest.raises(BenchModelError, match="not a Parts run"):
        bench_model.part_from_run(bench_model.RF_ID, folder)


def test_sweep_stopped_before_any_take_is_skipped(tmp_path: Path) -> None:
    folder = write(dataclasses.replace(BENCH, error_after_rounds=5), SMALL, tmp_path)
    assert not (folder / "meas.csv").is_file()
    with pytest.raises(IncompleteRunError):
        bench_analysis.load(folder)


def test_sweep_stopped_part_way_is_analysed_with_a_warning(tmp_path: Path) -> None:
    plan = dataclasses.replace(SMALL, hold_rounds=10, settle_rounds=5, rounds=20)
    folder = write(dataclasses.replace(BENCH, error_after_rounds=15), plan, tmp_path)
    run, loaded = bench_analysis.load(folder)
    assert runs.stopped_early(run.meta) and len(run.takes) == 2  # the hold and one settle
    result = bench_analysis.analyse(run, loaded, model_of(NEURON), IDENTITY, "id")
    assert f"0 of {len(plan.sequence)} points measured" in result.warnings
    assert result.slope is None and not result.slope_ok


def test_report_and_results_files(tmp_path: Path) -> None:
    result = analysed(BENCH, SMALL, tmp_path)
    folder = bench_report.write_results(result, tmp_path / "out")
    assert (folder / "bench.png").is_file()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["swept"] == "x1" and len(summary["points"]) == len(SMALL.sequence)
    text = bench_report.report(result)
    assert "limit 0.2%" in text and "limit 5.0 mV" in text


def test_committed_bench_file_names_real_runs() -> None:
    """data/build/bench.json resolves against data/raw/ (Q15: nothing typed in by hand)."""
    from kiris import calibration

    # The model's C0 is the pin in force for its Vos run (DR-26), not the newest pin:
    # since the first diff4 pin (DR-29) the newest can't convert the se3 Vos run.
    model = bench_model.load(calibration.load_c0(bench_model.model_calibration()))
    assert model.rf.run_id == "Parts_2026-12-12T13-24"
    assert 0.99 < model.rf.ratio / model.weights[0].ratio < 1.02
    assert 0.0 < model.vos < 0.01


def test_role_of_runs_in_bench_file(tmp_path: Path) -> None:
    path = tmp_path / "bench.json"
    path.write_text(
        json.dumps(
            {
                "parts": {"BENCH.h1.rf": "Parts_a"},
                "vos": {"run": "C1_a"},
                "superseded": {"Parts_b": "warm"},
            }
        )
    )
    assert bench_model.role_of("Parts_a", path) == "BENCH.h1.rf in the BENCH model"
    assert bench_model.role_of("C1_a", path) == "Vos in the BENCH model"
    assert bench_model.role_of("Parts_b", path) == "superseded: warm"
    assert bench_model.role_of("Parts_c", path) == "not used by the BENCH model"


def test_kink_outside_the_limit_fails(tmp_path: Path) -> None:
    """Vos 3 mV higher in the circuit than in the model moves the kink about 12 mV (NG ~ 4)."""
    built = dataclasses.replace(BENCH, neuron=dataclasses.replace(NEURON, vos=6.3e-3))
    folder = write(built, SMALL, tmp_path)
    result = bench_analysis.analyse(*bench_analysis.load(folder), model_of(NEURON), IDENTITY, "id")
    assert (result.kink_diff_mv or 0) > bench_analysis.KINK_LIMIT_MV and not result.kink_ok


def test_soft_knee_is_reported_and_kept_out_of_the_slope(tmp_path: Path) -> None:
    """DR-18: a rounded kink biases a fit that starts 30 mV above it, not one from 0.2 V."""
    soft = dataclasses.replace(BENCH, neuron=dataclasses.replace(NEURON, knee_v=0.020))
    plan = bench.Plan(swept="x1", rounds=40)  # DR-31: see test_model_finds_a_wrong_part
    result = bench_analysis.analyse(
        *bench_analysis.load(write(soft, plan, tmp_path)), model_of(NEURON), IDENTITY, "id"
    )
    assert abs(result.slope_error_pct or 1) < 0.05 and result.slope_ok
    assert (result.slope_from_margin_pct or 0) < -0.05  # the old fit range sees the knee
    knee = result.knee
    assert knee is not None
    assert knee.peak_mv == pytest.approx(0.020e3 * np.log(2), abs=1.5)  # softplus at 0
    assert knee.from_mv < 0 < knee.to_mv and abs(knee.at_mv) < 10
    assert result.rms_near_mv > result.rms_far_on_mv
    assert result.off_ok


def test_off_level_outside_the_limit_fails(tmp_path: Path) -> None:
    """The model's Vos 2 mV above the circuit's: the off level misses by about 2 mV."""
    folder = write(BENCH, SMALL, tmp_path)
    wrong = model_of(dataclasses.replace(NEURON, vos=NEURON.vos + 2e-3))
    result = bench_analysis.analyse(*bench_analysis.load(folder), wrong, IDENTITY, "id")
    assert result.off_diff_mv == pytest.approx(-2.0, abs=0.3) and not result.off_ok


def test_slope_needs_points_far_above_the_kink(tmp_path: Path) -> None:
    plan = bench.Plan(swept="x1", coarse=(1900, 2200, 20), fine=(2000, 2060, 10), rounds=10)
    result = analysed(BENCH, plan, tmp_path)
    assert result.slope is None and not result.slope_ok
    assert any("0.2 V above the kink" in w for w in result.warnings)
    assert result.slope_from_margin_pct is not None and result.kink_ok


def test_soft_knee_is_kept_out_of_the_off_level(tmp_path: Path) -> None:
    """DR-20: the knee lifts h just below the kink; the off level is averaged past it."""
    soft = dataclasses.replace(BENCH, neuron=dataclasses.replace(NEURON, knee_v=0.040))
    plan = bench.Plan(swept="x1", rounds=10)
    result = bench_analysis.analyse(
        *bench_analysis.load(write(soft, plan, tmp_path)), model_of(NEURON), IDENTITY, "id"
    )
    assert abs(result.off_diff_mv or 99) < 0.3 and result.off_ok
    assert (result.off_from_margin_mv or 0) > (result.off_diff_mv or 0) + 0.5


def test_bench_file_pins_its_calibration(tmp_path: Path) -> None:
    """DR-20: BENCH results use the C0 file bench.json names, not the newest one."""
    pinned = bench_model.pinned_calibration()
    assert pinned.name == "C0_2026-12-18T22-34.json"  # first diff4 pin (DR-29), owner 2026-12-18
    doc = json.loads(bench_model.BENCH_FILE.read_text())
    del doc["calibration"]
    unpinned = tmp_path / "bench.json"
    unpinned.write_text(json.dumps(doc))
    with pytest.raises(bench_model.BenchModelError, match="pins no calibration"):
        bench_model.pinned_calibration(unpinned)
    doc["calibration"] = {"pins": [{"file": "C0_missing.json"}]}
    unpinned.write_text(json.dumps(doc))
    with pytest.raises(bench_model.BenchModelError, match="missing"):
        bench_model.pinned_calibration(unpinned)


FIRST, SECOND = "C0_2026-12-11T22-25.json", "C0_2026-12-17T13-50.json"
THIRD = "C0_2026-12-17T18-06.json"  # first C0 with the discard firmware (DR-27)
FOURTH = "C0_2026-12-18T22-34.json"  # first diff4 C0 (DR-29)


def pin_name(run_id: str, before: bool = False) -> str | None:
    found = bench_model.pin_for_run(run_id, before=before)
    return found.name if found else None


def test_each_run_uses_the_pin_in_force_when_it_was_taken() -> None:
    """DR-26: a re-pin leaves earlier runs on the file pinned when they were taken."""
    assert [p.name for p in bench_model.pins()] == [FIRST, SECOND, THIRD, FOURTH]
    assert pin_name("C1_2026-12-11T14-46") == FIRST  # older than every pin: the first
    assert pin_name("BENCH_2026-12-12T15-51") == FIRST
    assert pin_name("C0_2026-12-17T13-50") == SECOND
    assert pin_name("Pack_2026-12-17T17-22") == SECOND  # between 13-50 and 18-06
    assert pin_name("C0_2026-12-17T18-06") == THIRD
    assert pin_name("BENCH_2026-12-18T09-00-2") == THIRD
    assert pin_name("C0_2026-12-18T22-12") == THIRD  # diff4, before the first diff4 pin
    assert pin_name("C0_2026-12-18T22-34") == FOURTH
    assert pin_name("CHECK_2026-12-18T23-19") == FOURTH
    # Dated Vos history: the 12-12 sweeps keep C1 12-11 14-46 (first pin); the 12-17
    # sweeps use C1 12-17 19-49, taken under 18-06 (owner, 2026-12-17); the newest Vos,
    # C1 12-19 00-24, was taken under 22-34 (owner, 2026-12-19).
    assert bench_model.model_calibration(run_id="BENCH_2026-12-12T15-51").name == FIRST
    assert bench_model.model_calibration(run_id="BENCH_2026-12-17T20-04").name == THIRD
    assert bench_model.model_calibration().name == FOURTH


def test_a_c0_run_is_judged_against_the_pin_before_it() -> None:
    assert pin_name("C0_2026-12-11T22-25", before=True) is None
    assert pin_name("C0_2026-12-15T22-33", before=True) == FIRST
    assert pin_name("C0_2026-12-17T13-50", before=True) == FIRST
    assert pin_name("C0_2026-12-17T13-50-2", before=True) == SECOND
    assert pin_name("C0_2026-12-17T18-06", before=True) == SECOND
    assert pin_name("C0_2026-12-18T22-34", before=True) == THIRD


def test_pins_are_ordered_by_run_time(tmp_path: Path) -> None:
    doc = json.loads(bench_model.BENCH_FILE.read_text())
    doc["calibration"]["pins"].reverse()
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(doc))
    assert bench_model.pinned_calibration(path).name == FOURTH
    with pytest.raises(BenchModelError, match="no run time"):
        bench_model.run_time("not_a_run")


def test_pre_rewire_bench_runs_stay_on_the_first_pin() -> None:
    for run_id in ("BENCH_2026-12-12T14-10", "BENCH_2026-12-12T15-57"):
        assert bench_report.calibration_for(paths.RAW_DIR / run_id)[1] == FIRST


def test_vos_history_picks_the_run_in_force(tmp_path: Path) -> None:
    """Owner, 2026-12-17: a newer C1 never re-judges sweeps taken before it."""
    path = tmp_path / "bench.json"
    older = {"run": "C1_2026-12-11T14-46", "node": "h1"}
    newer = {"run": "C1_2026-12-17T19-49", "node": "h4"}
    path.write_text(json.dumps({"vos": [newer, older]}))  # order in the file doesn't matter
    assert [e["run"] for e in bench_model.vos_entries(path)] == [older["run"], newer["run"]]
    assert bench_model.vos_for_run("C1_2026-12-10T09-00", path)["run"] == older["run"]
    assert bench_model.vos_for_run("BENCH_2026-12-12T15-51", path)["run"] == older["run"]
    assert bench_model.vos_for_run("C1_2026-12-17T19-49", path)["node"] == "h4"
    assert bench_model.vos_for_run("BENCH_2026-12-17T20-04", path)["run"] == newer["run"]
    assert bench_model.vos_for_run(None, path)["run"] == newer["run"]
    assert bench_model.role_of(older["run"], path) == "Vos in the BENCH model"
    assert bench_model.role_of(newer["run"], path) == "Vos in the BENCH model"
    path.write_text(json.dumps({"vos": []}))
    with pytest.raises(BenchModelError, match="names no Vos run"):
        bench_model.vos_entries(path)


def test_model_uses_the_vos_in_force_for_the_run(tmp_path: Path) -> None:
    ids = [bench_model.RF_ID, *bench_model.WEIGHT_IDS]
    parts = {pid: jig_run(tmp_path, f"{pid}; test", 10_000.0).name for pid in ids}
    old = vos_run(tmp_path, 3e-3).name
    new = vos_run(tmp_path, 6e-3).name  # same minute: run time (t, 2) is after (t, 1)
    path = tmp_path / "bench.json"
    entries = [{"run": old, "node": "h1"}, {"run": new, "node": "h1"}]
    path.write_text(json.dumps({"parts": parts, "vos": entries}))
    early = bench_model.load(IDENTITY, path, raw=tmp_path, run_id=old)
    late = bench_model.load(IDENTITY, path, raw=tmp_path, run_id=new)
    assert early.vos_run == old and early.vos == pytest.approx(3e-3, abs=2e-4)
    assert late.vos_run == new and late.vos == pytest.approx(6e-3, abs=2e-4)


def test_slope_fit_removes_drift_of_the_unswept_inputs() -> None:
    """DR-31: ref drifting against the DACs moves the unswept inputs during the sweep."""
    model = model_of(NEURON)
    x1 = np.linspace(-0.9, -0.2, 15)
    drift = np.linspace(0.0, -0.030, 15)  # x2 and x3 fall 30 mV against ref as x1 rises
    pts = []
    for a, d in zip(x1, drift, strict=True):
        x = (float(a), 0.025 + float(d), 0.035 + float(d))
        h = float(model.v_lin(np.array(x))[0])
        pts.append(bench_analysis.Point(2000, "up", x, h, None, 0.0, 0.0, h, h, "on", False))
    corrected = bench_analysis._slope_fit(pts, 0, model)
    plain = bench_analysis._fit(pts, 0)
    assert corrected is not None and plain is not None
    assert corrected[0] == pytest.approx(model.slope(0), rel=1e-9)
    assert abs(plain[0] / model.slope(0) - 1) > 0.03  # the old fit takes the drift as slope
    assert bench_analysis._slope_fit(pts[:2], 0, model) is None


def test_kink_line_removes_drift_of_the_unswept_inputs() -> None:
    """DR-31: the kink's on line is corrected like the slope, then read at the mean inputs."""
    model = model_of(NEURON)
    x1 = np.linspace(-0.6, -0.1, 12)
    drift = np.linspace(0.0, -0.030, 12)
    on = []
    for a, d in zip(x1, drift, strict=True):
        x = (float(a), 0.025 + float(d), 0.035 + float(d))
        h = float(model.v_lin(np.array(x))[0])
        on.append(bench_analysis.Point(2000, "up", x, h, None, 0.0, 0.0, h, h, "on", False))
    others = np.mean([p.x for p in on], axis=0)
    kink = bench_analysis._kink(on, model.h_off, others, 0, model)
    assert kink == pytest.approx(model.kink(0, others), abs=1e-9)
    plain = bench_analysis._fit(on, 0)
    assert plain is not None
    assert abs((model.h_off - plain[1]) / plain[0] - model.kink(0, others)) > 0.005  # 5 mV off
    assert bench_analysis._kink(on[:2], model.h_off, others, 0, model) is None
