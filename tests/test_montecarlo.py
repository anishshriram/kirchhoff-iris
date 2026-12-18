"""Monte Carlo (S3): part parsing, each source, readings, calibration, and the analysis."""

import numpy as np
import pytest

from kiris import circuit, picker
from kiris import montecarlo as mc
from kiris import positions as pos
from kiris.convert import FloatArray
from kiris.experiments import s3

Built = tuple[mc.Build, FloatArray]


@pytest.fixture(scope="module")
def built() -> Built:
    return s3.setup()


def test_values_parse_like_the_kit_names() -> None:
    assert mc.ohms_of("150") == 150.0
    assert mc.ohms_of("2.2k") == 2200.0
    assert mc.ohms_of("1M") == 1e6
    with pytest.raises(ValueError):
        mc.ohms_of("2k2")


def test_every_picker_label_parses_back() -> None:
    for part in picker.candidates(sorted(picker.default_stock())):
        back = mc.parse_part(part.label)
        assert back.kind == part.kind, part.label
        assert back.ohms == pytest.approx(part.ohms, rel=1e-12), part.label


def test_placement_parts_match_their_nominal_values(built: Built) -> None:
    build, _ = built
    for pid, part in build.parts.items():
        assert part.ohms == pytest.approx(build.nominal[pid], abs=0.06), pid  # csv keeps 0.1 ohm


def test_no_sources_is_the_trained_network(built: Built) -> None:
    build, x = built
    trial = mc.draw(build, mc.Spec(), (), np.random.default_rng(1))
    assert trial.params.ohms == build.ideal
    assert not any(trial.params.vos.values())
    assert (trial.params.v_ref, trial.v5) == (2.5, 5.0)
    readings, _, _ = mc.run_trials(build, mc.Spec(), (), x, 2, 1)
    assert np.allclose(readings, mc.model(build, "M1", x), atol=1e-12)  # S2: M1 is the network


def test_rounding_alone_is_m2(built: Built) -> None:
    build, x = built
    readings, _, _ = mc.run_trials(build, mc.Spec(), ("rounding",), x, 2, 1)
    assert np.allclose(readings, mc.model(build, "M2", x), atol=1e-12)


def test_tolerance_is_drawn_per_physical_part() -> None:
    single = picker.Part((10e3,), picker.SINGLE)
    pair = picker.Part((10e3, 10e3), picker.SERIES)
    positions = (
        pos.Position("L1.x1bar.ra", "L1", "x1bar", "ra", pos.Role.INPUT, "x1", 10e3),
        pos.Position("L1.x1bar.rb", "L1", "x1bar", "rb", pos.Role.FEEDBACK, "x1bar", 20e3),
    )
    build = mc.Build(positions, {"L1.x1bar.ra": single, "L1.x1bar.rb": pair}, {})
    rng = np.random.default_rng(2)
    draws = [mc.draw(build, mc.Spec(), ("tolerance",), rng).params.ohms for _ in range(4000)]
    sd_single = np.std([d["L1.x1bar.ra"] / 10e3 - 1 for d in draws])
    sd_pair = np.std([d["L1.x1bar.rb"] / 20e3 - 1 for d in draws])
    assert sd_single == pytest.approx(0.0085, rel=0.05)
    assert sd_pair == pytest.approx(0.0085 / np.sqrt(2), rel=0.05)  # two parts average out


def test_switching_a_source_leaves_the_others_draws(built: Built) -> None:
    build, _ = built
    alone = mc.draw(build, mc.Spec(), ("vos",), np.random.default_rng(5))
    every = mc.draw(build, mc.Spec(), mc.SOURCES, np.random.default_rng(5))
    assert alone.params.vos == every.params.vos
    assert all(abs(v) <= 4.5e-3 for v in every.params.vos.values())
    assert 4.95 <= every.v5 <= 5.02
    top, bot = every.divider
    assert every.params.v_ref == pytest.approx(every.v5 * bot / (top + bot) + every.ref_vos)


def test_unknown_source_is_refused(built: Built) -> None:
    build, _ = built
    with pytest.raises(ValueError, match="unknown"):
        mc.draw(build, mc.Spec(), ("noise",), np.random.default_rng(0))


def trial_at(v5: float, v_ref: float) -> mc.Trial:
    return mc.Trial(circuit.CircuitParams({}, {}, v_ref, v5), v5, (10e3, 10e3), 0.0)


def test_dac_rows_follow_the_supply_and_the_code() -> None:
    x = np.array([[-1.0, -0.3, 0.42, 1.0]])
    assert np.allclose(mc.dac_inputs(x, trial_at(5.0, 2.5), False), x)
    step = 5.0 / mc.DAC_CODES
    assert np.abs(mc.dac_inputs(x, trial_at(5.0, 2.5), True) - x).max() <= step / 2 + 1e-12
    # 5V low by 1%, ref at half of it: the rows scale with the supply (Q8, shared 5V)
    assert np.allclose(mc.dac_inputs(x, trial_at(4.95, 2.475), False), 0.99 * x)


def test_readings_are_node_minus_ref_in_adc_steps() -> None:
    v = np.array([0.0, 0.123456, -1.2])
    assert np.array_equal(mc.read(v, 2.5, None), v)
    got = mc.read(v, 2.50007, mc.ADC_LSB)
    assert np.abs(got - v).max() <= mc.ADC_LSB + 1e-12
    assert np.allclose(got / mc.ADC_LSB, np.round(got / mc.ADC_LSB))


def test_perfect_calibration_predicts_the_readings(built: Built) -> None:
    build, x = built
    rng = np.random.default_rng(4)
    trial = mc.draw(build, mc.Spec(), mc.SOURCES, rng)
    rows = mc.dac_inputs(x, trial, True)
    truth = mc.measured(circuit.simulate(build.positions, trial.params, rows))
    pred = mc.calibrated(build, trial, rows, mc.Calibration(0.0, 0.0), 1e-12, rng)
    assert np.abs(pred - truth).max() < 1e-9


def test_off_resistance_is_every_load_in_parallel(built: Built) -> None:
    build, _ = built
    r = mc.thevenin_off(build, build.nominal)
    assert sorted(r) == ["h1", "h2", "h3", "h4"]
    loads = [build.nominal[p.id] for p in build.positions if p.source == "h3"]
    assert r["h3"] == pytest.approx(1 / sum(1 / v for v in loads))


def test_margins_and_flips() -> None:
    m1 = np.zeros((2, 11))
    m1[0, 8:] = [0.1, 0.5, 0.3]  # class 2, margin 0.2
    m1[1, 8:] = [0.4, 0.0, 0.39]  # class 1, margin 0.01
    readings = np.repeat(m1[None], 4, axis=0)
    readings[:3, 1, 10] = 0.45  # flower 2 flips in 3 of 4 trials
    found = s3.flips(readings, readings, m1, m1)
    assert [f.m1_class for f in found] == [2, 1]
    assert found[0].m1_margin_mv == pytest.approx(200.0)
    assert (found[0].p_flip, found[1].p_flip) == (0.0, 0.75)


def test_node_stats() -> None:
    err = np.zeros((2, 3, 11))
    err[:, :, 4] = 0.003
    stats = s3.node_stats(err)
    assert stats["h1"]["rms_mv"] == pytest.approx(3.0)
    assert stats["x1"]["max_mv"] == 0.0


def test_analysis_end_to_end(built: Built) -> None:
    build, x = built
    result = s3.analyse(build, x, n=4)
    assert list(result.budget_vs_m1) == list(mc.SOURCES)
    assert len(result.flips) == len(x)
    assert set(result.calibrated) == {"0.1 mV", "0.5 mV", "1 mV"}
    assert result.ranges.hidden_pin_min_headroom_v > 0
