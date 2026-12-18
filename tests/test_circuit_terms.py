"""DR-28: finite open-loop gain and diode reverse current, against a direct KCL solve."""

import dataclasses
import math

import numpy as np
import pytest

from kiris import circuit, paths
from kiris import positions as pos
from kiris import weights_file as wf
from kiris.network import Network

A = 25_119.0  # the MCP6002 datasheet minimum, 88 dB
LEAK = 25e-9
DROP = 0.6


def one_neuron() -> tuple[pos.Position, ...]:
    """x1 -> h1 with w = +1 (Q6: through x1-bar, 10k), no bias, nothing on L2."""
    w1 = np.zeros((4, 4))
    w1[0, 0] = 1.0
    net = Network(w1=w1, b1=np.zeros(4), w2=np.zeros((3, 4)), b2=np.zeros(3))
    masks = wf.Masks(
        w1=w1 != 0, b1=np.zeros(4, bool), w2=np.zeros((3, 4), bool), b2=np.zeros(3, bool)
    )
    return pos.on_boards(pos.build(net, masks), ("L1",))


def params(positions: tuple[pos.Position, ...], aol: float, leak: float) -> circuit.CircuitParams:
    return dataclasses.replace(circuit.ideal_params(positions), aol=aol, diode_leak=leak)


def kcl_inverter(x: float, aol: float) -> float:
    """Ra = Rb = 10k, (+) at ref: solve V(-) and out from KCL and out = A * (0 - V(-))."""
    g = 1e-4
    # unknowns [v_minus, out]: g(x - vm) + g(out - vm) = 0 ; out + A vm = 0
    m = np.array([[-2 * g, g], [aol, 1.0]])
    return float(np.linalg.solve(m, [-g * x, 0.0])[1])


def kcl_hidden_on(xbar: float, aol: float, leak: float) -> float:
    """Conducting rectifier: R = Rf = 10k; D1 leaks `leak` into (-); pin = h + DROP."""
    g = 1e-4
    # unknowns [v_minus, h]: g(xbar - vm) + g(h - vm) + leak = 0 ; h + DROP = A(0 - vm)
    m = np.array([[-2 * g, g], [aol, 1.0]])
    return float(np.linalg.solve(m, [-g * xbar - leak, -DROP])[1])


def test_defaults_are_the_ideal_model() -> None:
    p = circuit.ideal_params(one_neuron())
    assert (p.aol, p.diode_leak) == (math.inf, 0.0)


def test_inverter_with_finite_gain() -> None:
    positions = one_neuron()
    nodes = circuit.simulate(positions, params(positions, A, 0.0), np.array([[0.5, 0, 0, 0]]))
    assert nodes.xbar[0, 0] == pytest.approx(kcl_inverter(0.5, A), abs=1e-12)
    assert nodes.xbar[0, 0] == pytest.approx(-0.5 / (1 + 2 / A), abs=1e-12)


def test_conducting_neuron_with_gain_and_leakage() -> None:
    positions = one_neuron()
    nodes = circuit.simulate(positions, params(positions, A, LEAK), np.array([[0.5, 0, 0, 0]]))
    expected = kcl_hidden_on(nodes.xbar[0, 0], A, LEAK)
    assert nodes.h[0, 0] == pytest.approx(expected, abs=1e-12)
    assert nodes.h[0, 0] < 0.5  # every term pulls h down


def test_leakage_alone_is_rf_times_the_current() -> None:
    positions = one_neuron()
    x = np.array([[0.5, 0, 0, 0]])
    plain = circuit.simulate(positions, circuit.ideal_params(positions), x)
    leaky = circuit.simulate(positions, params(positions, math.inf, LEAK), x)
    assert leaky.h[0, 0] - plain.h[0, 0] == pytest.approx(-10e3 * LEAK, abs=1e-15)
    assert np.array_equal(leaky.xbar, plain.xbar)  # inverters have no diodes


def test_off_neuron_loses_the_leakage_through_its_loads() -> None:
    model = wf.load(paths.WEIGHTS_JSON)
    full = pos.build(model.network, model.masks)
    p = params(full, math.inf, LEAK)
    loads = [p.ohms[q.id] for q in full if q.source == "h3"]
    r_off = 1 / sum(1 / r for r in loads)
    assert circuit.hidden_off_level("h3", full, p) == pytest.approx(-LEAK * r_off, abs=1e-15)
    alone = one_neuron()  # only Rf on h
    off = circuit.simulate(alone, params(alone, math.inf, LEAK), np.array([[-0.5, 0, 0, 0]]))
    assert off.h[0, 0] == pytest.approx(-LEAK * 10e3, abs=1e-15)


def test_terms_vanish_as_they_go_to_zero() -> None:
    model = wf.load(paths.WEIGHTS_JSON)
    full = pos.build(model.network, model.masks)
    x = np.random.default_rng(3).uniform(-1, 1, (50, 4))
    ideal = circuit.simulate(full, circuit.ideal_params(full), x)
    near = circuit.simulate(full, params(full, 1e15, 1e-21), x)
    np.testing.assert_allclose(near.y, ideal.y, atol=1e-11)
