"""L1 sweeps: C2 inverter fits and C4 per-neuron ReLU checks (roadmap 6.5, 6.8, DR-34)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kiris import positions as pos
from kiris import results, runs
from kiris.capture import csv_text
from kiris.clock import local_now
from kiris.convert import identity
from kiris.experiments import l1_analysis, l1_c4, l1_model, l1_report, l1_sweep
from kiris.experiments.bench_analysis import OFF_FROM_V
from kiris.experiments.l1_model import Inverter, L1ModelError
from kiris.experiments.l1_plan import (
    HIGH_CODE,
    LOW_CODE,
    Plan,
    PlanError,
    c2_plan,
    c4_plan,
    choose,
)
from kiris.fake_firmware import FakeBench
from kiris.instrument import FakeInstrument

POSITIONS = l1_model.l1_positions()
VOS = {"L1.x1bar": 1.0e-3, "L1.x2bar": -0.8e-3, "L1.x3bar": 0.5e-3, "L1.x4bar": 1.2e-3}
VOS_H2 = 1.5e-3


@pytest.fixture(autouse=True)
def no_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIRIS_PORT", "")


def fake(plan: Plan, vos: dict[str, float]) -> FakeBench:
    params = l1_sweep.fake_params()
    params = replace(params, vos={**params.vos, **vos})
    return FakeBench(boards=frozenset({"IO", "L1"}), adc="diff4", probes=plan.probes, params=params)


def take(root: Path, plan: Plan, bench: FakeBench) -> Path:
    plan = replace(plan, rounds=8, settle_rounds=1, hold_rounds=20)
    instrument = FakeInstrument(bench)
    instrument.wait_ready()
    version = instrument.version()
    found, stopped = l1_sweep.acquire(instrument, plan)
    assert stopped is None
    meta = runs.build_metadata(
        experiment=plan.experiment,
        when=local_now(),
        version=version,
        boards=sorted(bench.boards),
        power=runs.FAKE_POWER,
        n_avg=plan.rounds,
        notes=l1_sweep.describe(plan),
        fake=True,
    )
    files = {
        "serial.log": "\n".join(line.format() for line in instrument.log) + "\n",
        "plan.json": plan.to_json(),
        "meas.csv": csv_text(found, bench.layout),
    }
    return runs.write_run(root, meta, files)


# Plans


def test_c2_plan_reads_xbar_lines_on_borrowed_y_channels() -> None:
    plan = c2_plan(("x2bar", "x4bar"))
    assert plan.probes == (("y1", "x2bar"), ("y2", "x4bar"))
    assert plan.swept == ("x2", "x4")
    assert plan.codes[0] == LOW_CODE and plan.codes[-1] == HIGH_CODE
    assert len(plan.sequence) == 2 * 2 * len(plan.codes)
    assert plan.setting("x4", 1500) == (2048, 2048, 2048, 1500)
    with pytest.raises(PlanError):
        c2_plan(("x1bar", "x2bar", "x3bar", "x4bar"))


def test_plan_json_round_trips() -> None:
    plan = c4_plan(choose("h3", POSITIONS), "h3")
    assert Plan.from_json(plan.to_json()) == plan


def test_plans_keep_q3_input_range() -> None:
    with pytest.raises(PlanError):
        Plan("C2", ("x1",), (2048, 2048, 2048, HIGH_CODE + 1), ())
    with pytest.raises(PlanError):
        Plan("C4", ("x1",), (2048,) * 4, ())  # C4 names its neuron


def test_choose_prefers_no_held_inputs_and_the_steepest_input() -> None:
    choice = choose("h2", POSITIONS)
    assert choice.swept == "x4" and choice.held == 0 and choice.enough
    plan = c4_plan(choice, "h2")
    assert plan.probe_map == {"h2.minus": "spare", "h2.out": "y3"}
    assert plan.fine is not None and plan.fine[0] < choice.kink_code < plan.fine[1]


def test_choose_holds_inputs_when_the_kink_is_out_of_range_at_rest() -> None:
    # h3: z = +0.69 V with every input at 2048, so no sweep from rest turns it off.
    choice = choose("h3", POSITIONS)
    assert choice.held >= 1
    assert LOW_CODE <= choice.kink_code <= HIGH_CODE
    assert not choice.enough  # only ~0.23 V below the kink within +-1 V (Q3)


def test_choose_refuses_an_input_the_neuron_does_not_use() -> None:
    with pytest.raises(PlanError):
        choose("h3", POSITIONS, swept="x1")  # h3 has no x1 weight (placement.csv)


# Model


def test_model_slope_goes_through_the_inverter_fit() -> None:
    model = l1_model.load({"x4bar": Inverter(-0.99, 0.0, "C2_test")})
    rf, r = model.ohms["L1.h1.rf"], model.ohms["L1.h1.x4bar"]
    assert model.slope("h1", "x4") == pytest.approx(-rf / r * -0.99)
    assert model.inverters["x1bar"].source == "parts"


def test_model_bias_line_is_minus_measured_ref() -> None:
    model = l1_model.load({})
    x = np.zeros((1, 4))
    low = model.v_lin("h1", x, np.array([2.40]), 0.0)
    high = model.v_lin("h1", x, np.array([2.50]), 0.0)
    rf, rb = model.ohms["L1.h1.rf"], model.ohms["L1.h1.bias"]
    assert (high - low)[0] == pytest.approx(rf / rb * 0.10)  # b > 0 goes to GND (Q6)


def test_model_refuses_a_bias_on_5v() -> None:
    model = l1_model.load({})
    bias = next(p for p in model.positions if p.id == "L1.h1.bias")
    moved = tuple(replace(p, source=pos.FIVE_V) if p is bias else p for p in model.positions)
    with pytest.raises(L1ModelError, match="5V"):
        replace(model, positions=moved).v_lin("h1", np.zeros((1, 4)), np.array([2.5]), 0.0)


# End to end on the fake


def test_c2_fits_recover_inverter_gain_and_offset(tmp_path: Path) -> None:
    plan = c2_plan(("x1bar", "x2bar", "x3bar"))
    folder = take(tmp_path, plan, fake(plan, VOS))
    result = l1_report.analyse_c2(folder)
    by_name = {f.name: f for f in result.fits}
    params = l1_sweep.fake_params()
    for name in ("x1bar", "x2bar", "x3bar"):
        ra, rb = params.ohms[f"L1.{name}.ra"], params.ohms[f"L1.{name}.rb"]
        fit = by_name[name]
        assert fit.gain == pytest.approx(-rb / ra, abs=2e-4)
        assert fit.offset_mv == pytest.approx(VOS[f"L1.{name}"] * (1 + rb / ra) * 1e3, abs=0.3)
        assert fit.gain_ok and fit.offset_ok


def test_c4_passes_with_vos_from_the_minus_node(tmp_path: Path) -> None:
    vos = {**VOS, "L1.h2": VOS_H2}
    c2a, c2b = c2_plan(("x1bar", "x2bar", "x3bar")), c2_plan(("x4bar",))
    take(tmp_path, c2a, fake(c2a, vos))
    take(tmp_path, c2b, fake(c2b, vos))
    plan = c4_plan(choose("h2", POSITIONS), "h2")
    folder = take(tmp_path, plan, fake(plan, vos))
    result = l1_report.analyse_c4(folder)
    assert result.vos_mv == pytest.approx(VOS_H2 * 1e3, abs=0.15)
    assert result.inverters["x4bar"].startswith("C2_")
    assert all(result.checks.values()), l1_report.report_c4(result)
    assert result.off_diff_mv is not None and abs(result.off_diff_mv) < 0.3
    assert [o.name for o in result.others] == ["h1", "h3", "h4"]


def test_h3_off_level_starts_0_15_v_below_its_kink(tmp_path: Path) -> None:
    """DR-35: h3's best sweep reaches 0.23 V below the kink, so 0.2 V left 2 points."""
    assert l1_c4.off_from_v("h3") == 0.15 and l1_c4.off_from_v("h1") == OFF_FROM_V
    plan = c4_plan(choose("h3", POSITIONS), "h3")
    folder = take(tmp_path, plan, fake(plan, {**VOS, "L1.h3": VOS_H2}))
    result = l1_report.analyse_c4(folder)
    assert result.off_from_v == 0.15 and result.off_points >= 6
    assert not any("below the kink" in w for w in result.warnings)
    assert result.checks["off_level"], l1_report.report_c4(result)
    assert "from 0.15 V below" in l1_report.report_c4(result)


def test_c4_without_c2_uses_parts_and_says_so(tmp_path: Path) -> None:
    plan = c4_plan(choose("h2", POSITIONS), "h2", out_column=None)
    folder = take(tmp_path, plan, fake(plan, {}))
    result = l1_report.analyse_c4(folder)
    assert set(result.inverters.values()) == {"parts"}
    assert not result.checks["out_off"]
    assert any("output not read" in w for w in result.warnings)


def test_make_results_analyses_c2_and_c4(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    c2 = c2_plan(("x4bar",))
    take(raw, c2, fake(c2, {}))
    plan = c4_plan(choose("h1", POSITIONS), "h1")
    take(raw, plan, fake(plan, {}))
    assert results.main(raw, out) == 0
    assert len(list((out / "C2").glob("*/summary.json"))) == 1
    assert len(list((out / "C4").glob("*/h.png"))) == 1


def test_sweep_show_prints_the_plan_without_measuring(capsys: pytest.CaptureFixture[str]) -> None:
    assert l1_sweep.main(["c4", "--neuron", "h4", "--show"]) == 0
    assert "C4 h4: sweep" in capsys.readouterr().out


def test_takes_skip_nothing_and_label_directions(tmp_path: Path) -> None:
    plan = c2_plan(("x4bar",))
    folder = take(tmp_path, plan, fake(plan, {}))
    run, loaded = l1_analysis.load(folder)
    found = l1_analysis.takes(run, loaded, identity(run.layout))
    assert len(found) == len(loaded.sequence)
    assert found[0].direction == "up" and found[-1].direction == "down"
    assert found[0].code == found[-1].code == LOW_CODE
