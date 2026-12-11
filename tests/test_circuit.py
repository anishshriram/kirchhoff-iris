"""The Q6 circuit-model equations, checked against values worked out by hand."""

import dataclasses

import numpy as np
import pytest

from kiris import circuit, paths
from kiris import positions as pos
from kiris import weights_file as wf
from kiris.network import Network

ONE = np.array([1.0])


def _one_neuron(w: float, b: float) -> tuple[pos.Position, ...]:
    """Positions for a network whose only parts are w (x1 -> h1) and b (on h1)."""
    w1, b1 = np.zeros((4, 4)), np.zeros(4)
    w1[0, 0], b1[0] = w, b
    net = Network(w1=w1, b1=b1, w2=np.zeros((3, 4)), b2=np.zeros(3))
    masks = wf.Masks(w1=w1 != 0, b1=b1 != 0, w2=np.zeros((3, 4), bool), b2=np.zeros(3, bool))
    return pos.build(net, masks)


def test_linear_stage_by_hand() -> None:
    # Two inputs: 0.6 V through 20k and -2.5 V through 62.5k, Rf = 10k, Vos = 2 mV.
    v = circuit.linear_stage(10e3, [(20e3, 0.6 * ONE), (62.5e3, -2.5 * ONE)], 0.002)
    noise_gain = 1 + 10e3 / 20e3 + 10e3 / 62.5e3  # 1.66
    assert v[0] == pytest.approx(-0.3 + 0.4 + 0.002 * noise_gain, abs=1e-15)


def test_inverter_offset_doubles_for_matched_pair() -> None:
    # Q6 inverter, Ra = Rb: x-bar = -x + 2 Vos.
    v = circuit.linear_stage(10e3, [(10e3, 0.7 * ONE)], -0.003)
    assert v[0] == pytest.approx(-0.7 - 0.006, abs=1e-15)


def test_rectifier() -> None:
    v = np.array([-0.5, -0.001, 0.0, 0.2])
    np.testing.assert_array_equal(circuit.rectify(v, 0.0), [0.0, 0.0, 0.0, 0.2])
    np.testing.assert_array_equal(circuit.rectify(v, 0.004), [0.004, 0.004, 0.004, 0.2])
    np.testing.assert_array_equal(circuit.rectify(v, -0.004), [-0.004, -0.001, 0.0, 0.2])


def test_hidden_offset_through_noise_gain() -> None:
    # w = 0.5 (20k from x1bar), b = 0.4 (62.5k to GND), Vos(h1) = 2 mV.
    positions = _one_neuron(0.5, 0.4)
    ideal = circuit.ideal_params(positions)
    params = dataclasses.replace(ideal, vos={**ideal.vos, "L1.h1": 0.002})
    nodes = circuit.simulate(positions, params, np.array([[0.6, 0.0, 0.0, 0.0]]))
    assert nodes.z[0, 0] == pytest.approx(0.3 + 0.4 + 0.002 * 1.66, abs=1e-12)
    assert nodes.h[0, 0] == nodes.z[0, 0]


def test_supply_shifts_only_the_5v_bias() -> None:
    # Q6: v(5V) = V_5V - V_ref. A 4.98 V rail with ref held at 2.5 V scales a
    # negative bias by 2.48 / 2.5; a positive bias (to GND, -V_ref) is unchanged.
    x = np.zeros((1, 4))
    neg, plus = _one_neuron(0.5, -0.4), _one_neuron(0.5, 0.4)
    low = dataclasses.replace(circuit.ideal_params(neg), v_5v=4.98)
    assert circuit.simulate(neg, low, x).z[0, 0] == pytest.approx(-0.4 * 2.48 / 2.5, abs=1e-12)
    low = dataclasses.replace(circuit.ideal_params(plus), v_5v=4.98)
    assert circuit.simulate(plus, low, x).z[0, 0] == pytest.approx(0.4, abs=1e-12)


def test_model_uses_the_given_resistors() -> None:
    model = wf.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    ideal = circuit.ideal_params(positions)
    pid = "L1.h1.x4bar"  # w = +1.119
    params = dataclasses.replace(ideal, ohms={**ideal.ohms, pid: ideal.ohms[pid] * 1.01})
    x = np.array([[0.0, 0.0, 0.0, 0.8]])
    dz = circuit.simulate(positions, params, x).z - circuit.simulate(positions, ideal, x).z
    w = model.network.w1[0, 3]
    assert dz[0, 0] == pytest.approx(w * 0.8 * (1 / 1.01 - 1), abs=1e-12)
    np.testing.assert_array_equal(dz[0, 1:], 0.0)


def test_neuron_with_no_inputs() -> None:
    # h2 has only Rf as input, so V_lin = Vos(h2); its node also carries the h2-bar
    # inverter's Ra (10k), so h_off = (Vos(h2) + Vos(h2bar)) / 2 (DR-12).
    positions = _one_neuron(0.5, 0.4)
    ideal = circuit.ideal_params(positions)
    x = np.zeros((3, 4))
    # V_lin = -3 mV is below h_off = -1 mV: D2 off, the load holds h at h_off.
    off = dataclasses.replace(ideal, vos={**ideal.vos, "L1.h2": -0.003, "L2.h2bar": 0.001})
    np.testing.assert_allclose(circuit.simulate(positions, off, x).h[:, 1], -0.001, atol=1e-15)
    # V_lin = +3 mV is above h_off = +1 mV: D2 conducts and h = V_lin = Vos (Q11 C1).
    on = dataclasses.replace(ideal, vos={**ideal.vos, "L1.h2": 0.003, "L2.h2bar": -0.001})
    np.testing.assert_allclose(circuit.simulate(positions, on, x).h[:, 1], 0.003, atol=1e-15)


def test_off_level_by_hand() -> None:
    # 10k to +3 mV, 10k to -1 mV, 5k to +2 mV: weights 1/4, 1/4, 1/2.
    level = circuit.off_level([(10e3, 0.003), (10e3, -0.001), (5e3, 0.002)])
    assert level == pytest.approx(0.25 * 0.003 - 0.25 * 0.001 + 0.5 * 0.002, abs=1e-15)
    assert circuit.off_level([(10e3, 0.004)]) == pytest.approx(0.004, abs=1e-15)  # Q6 case
    with pytest.raises(ValueError):
        circuit.off_level([])


def test_off_level_on_trained_network() -> None:
    # h1 carries Rf (10k), the h1-bar Ra (10k) and L2.y2.h1 (w = -2, 5k): DR-12 weights.
    model = wf.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    ideal = circuit.ideal_params(positions)
    vos = {**ideal.vos, "L1.h1": 0.004, "L2.h1bar": -0.002, "L2.y2": 0.001, "L2.y1": 0.009}
    params = dataclasses.replace(ideal, vos=vos)
    level = circuit.hidden_off_level("h1", positions, params)
    # y1 connects to h1-bar (w > 0), not to h1, so its offset doesn't count.
    assert level == pytest.approx(0.25 * 0.004 - 0.25 * 0.002 + 0.5 * 0.001, abs=1e-15)


def test_rectifier_branches_meet_at_off_level() -> None:
    v = np.array([0.0015, 0.0020, 0.0025])
    np.testing.assert_array_equal(circuit.rectify(v, 0.002), [0.002, 0.002, 0.0025])


def test_stage_without_feedback_rejected() -> None:
    positions = tuple(p for p in _one_neuron(0.5, 0.4) if p.id != "L1.h1.rf")
    with pytest.raises(ValueError, match=r"L1\.h1 "):
        circuit.simulate(positions, circuit.ideal_params(positions), np.zeros((1, 4)))


def test_params_must_match_positions() -> None:
    positions = _one_neuron(0.5, 0.4)
    ideal = circuit.ideal_params(positions)
    x = np.zeros((1, 4))
    ohms = {k: v for k, v in ideal.ohms.items() if k != "L1.h1.bias"}
    missing = dataclasses.replace(ideal, ohms=ohms)
    extra = dataclasses.replace(ideal, ohms={**ideal.ohms, "L2.y1.h1": 10e3})
    no_vos = dataclasses.replace(ideal, vos={k: v for k, v in ideal.vos.items() if k != "L2.y3"})
    for bad in (missing, extra, no_vos):
        with pytest.raises(ValueError):
            circuit.simulate(positions, bad, x)
    with pytest.raises(ValueError):
        circuit.simulate(positions, ideal, np.zeros((1, 3)))


def test_l1_alone() -> None:
    # Before L2 is built, only Rf is on h, so h_off = Vos(h) as in Q6 (DR-12).
    model = wf.load(paths.WEIGHTS_JSON)
    full = pos.build(model.network, model.masks)
    l1 = pos.on_boards(full, ("L1",))
    assert {p.board for p in l1} == {"L1"}
    ideal = circuit.ideal_params(l1)
    vos = {**ideal.vos, "L1.h2": 0.0035, "L2.h2bar": -0.001, "L2.y2": 0.002}
    params = dataclasses.replace(ideal, vos=vos)
    assert circuit.hidden_off_level("h2", l1, params) == pytest.approx(0.0035, abs=1e-15)
    x = np.random.default_rng(1).uniform(-1.0, 1.0, size=(200, 4))
    nodes = circuit.simulate(l1, params, x)
    assert np.isnan(nodes.hbar).all() and np.isnan(nodes.y).all()
    np.testing.assert_allclose(nodes.h[:, 1], np.maximum(nodes.z[:, 1], 0.0035), atol=1e-15)
    # L1 nodes are the same as in the full build when every Vos is zero.
    both = circuit.simulate(full, circuit.ideal_params(full), x)
    alone = circuit.simulate(l1, circuit.ideal_params(l1), x)
    np.testing.assert_array_equal(alone.h, both.h)
    np.testing.assert_array_equal(alone.xbar, both.xbar)


def test_unknown_board_rejected() -> None:
    with pytest.raises(ValueError):
        pos.on_boards(_one_neuron(0.5, 0.4), ("L3",))
