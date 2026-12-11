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


def test_neuron_with_no_inputs_sits_at_offset() -> None:
    positions = _one_neuron(0.5, 0.4)  # h2-h4 and all outputs have only Rf
    ideal = circuit.ideal_params(positions)
    params = dataclasses.replace(ideal, vos={**ideal.vos, "L1.h2": 0.003})
    nodes = circuit.simulate(positions, params, np.zeros((3, 4)))
    np.testing.assert_array_equal(nodes.h[:, 1], 0.003)  # follower: ref + Vos (Q11 C1)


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
