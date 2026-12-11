"""S2 (Q14): with ideal parts the circuit model equals the abstract network.

This test stays permanently (Q15; AGENTS.md hard rule 2). Ideal parts: exact
resistors (10k / |w|, 25k / |b|, 10k Rf and inverter pairs), Vos = 0,
V_ref = 2.5 V, V_5V = 5.0 V. The sign-convention tests check each Q6 case on
its own, and the rectifier test checks the off state h = Vos.
"""

import dataclasses

import numpy as np
import pytest

from kiris import circuit, data, paths
from kiris import network as nw
from kiris import positions as pos
from kiris import weights_file as wf

TOLERANCE = 1e-9  # volts; exact up to float rounding (about 1e-16)


@pytest.fixture(scope="module")
def model() -> wf.ModelFile:
    return wf.load(paths.WEIGHTS_JSON)


def _max_gap(network: nw.Network, masks: wf.Masks, x: nw.FloatArray) -> dict[str, float]:
    positions = pos.build(network, masks)
    got = circuit.simulate(positions, circuit.ideal_params(positions), x).named()
    want = nw.forward(network, x).named()
    assert got.keys() == want.keys()
    return {k: float(np.max(np.abs(got[k] - want[k]))) for k in want}


def test_all_150_flowers(model: wf.ModelFile) -> None:
    x = data.scale(data.load().features, model.scaling)
    gaps = _max_gap(model.network, model.masks, x)
    assert len(gaps) == 4 + 4 + 4 + 4 + 4 + 3  # x, x-bar, z, h, h-bar, y
    assert max(gaps.values()) < TOLERANCE, gaps


def test_random_inputs(model: wf.ModelFile) -> None:
    x = np.random.default_rng(0).uniform(-1.0, 1.0, size=(1000, 4))
    gaps = _max_gap(model.network, model.masks, x)
    assert max(gaps.values()) < TOLERANCE, gaps


def test_same_class_on_all_150(model: wf.ModelFile) -> None:
    x = data.scale(data.load().features, model.scaling)
    positions = pos.build(model.network, model.masks)
    y = circuit.simulate(positions, circuit.ideal_params(positions), x).y
    np.testing.assert_array_equal(nw.predict(y), nw.predict(nw.forward(model.network, x).y))


def _single(
    w1: tuple[int, int, float] | None = None,
    b1: tuple[int, float] | None = None,
    w2: tuple[int, int, float] | None = None,
    b2: tuple[int, float] | None = None,
) -> tuple[nw.Network, wf.Masks]:
    a1, c1, a2, c2 = np.zeros((4, 4)), np.zeros(4), np.zeros((3, 4)), np.zeros(3)
    if w1:
        a1[w1[0], w1[1]] = w1[2]
    if b1:
        c1[b1[0]] = b1[1]
    if w2:
        a2[w2[0], w2[1]] = w2[2]
    if b2:
        c2[b2[0]] = b2[1]
    net = nw.Network(w1=a1, b1=c1, w2=a2, b2=c2)
    return net, wf.Masks(w1=a1 != 0, b1=c1 != 0, w2=a2 != 0, b2=c2 != 0)


def _check_case(
    net: nw.Network, masks: wf.Masks, pid: str, source: str, x: nw.FloatArray
) -> nw.Nodes:
    positions = pos.build(net, masks)
    part = {p.id: p for p in positions}[pid]
    assert part.source == source
    nodes = circuit.simulate(positions, circuit.ideal_params(positions), x)
    want = nw.forward(net, x)
    for k, v in want.named().items():
        np.testing.assert_allclose(nodes.named()[k], v, rtol=0, atol=TOLERANCE, err_msg=k)
    return nodes


X = np.array([[-1.0, -0.5, 0.0, 0.5], [0.6, 0.2, -0.3, 1.0], [0.0, 0.0, 0.0, 0.0]])


def test_positive_weight_uses_inverted_row() -> None:
    nodes = _check_case(*_single(w1=(1, 2, 0.75), w2=(0, 1, 1.5)), "L1.h2.x3bar", "x3bar", X)
    assert nodes.z[1, 1] == pytest.approx(0.75 * -0.3)
    _check_case(*_single(w1=(1, 2, 0.75), w2=(0, 1, 1.5)), "L2.y1.h2bar", "h2bar", -X)


def test_negative_weight_uses_normal_row() -> None:
    nodes = _check_case(*_single(w1=(3, 0, -1.25), w2=(2, 3, -2.0)), "L1.h4.x1", "x1", X)
    assert nodes.z[0, 3] == pytest.approx(1.25)
    assert nodes.y[0, 2] == pytest.approx(-2.0 * 1.25)
    _check_case(*_single(w1=(3, 0, -1.25), w2=(2, 3, -2.0)), "L2.y3.h4", "h4", X)


def test_positive_bias_goes_to_gnd() -> None:
    nodes = _check_case(*_single(b1=(0, 0.4), b2=(1, 0.3)), "L1.h1.bias", pos.GND, X)
    np.testing.assert_allclose(nodes.h[:, 0], 0.4, rtol=0, atol=TOLERANCE)
    _check_case(*_single(b1=(0, 0.4), b2=(1, 0.3)), "L2.y2.bias", pos.GND, X)


def test_negative_bias_goes_to_5v() -> None:
    nodes = _check_case(*_single(b1=(2, -0.4), b2=(0, -0.7)), "L1.h3.bias", pos.FIVE_V, X)
    np.testing.assert_allclose(nodes.z[:, 2], -0.4, rtol=0, atol=TOLERANCE)
    np.testing.assert_array_equal(nodes.h[:, 2], 0.0)  # rectifier off
    np.testing.assert_allclose(nodes.y[:, 0], -0.7, rtol=0, atol=TOLERANCE)
    _check_case(*_single(b1=(2, -0.4), b2=(0, -0.7)), "L2.y1.bias", pos.FIVE_V, X)


def test_rectifier_off_state_is_off_level(model: wf.ModelFile) -> None:
    # DR-12: with D2 off, h2 rests at the conductance-weighted mean of the offsets at
    # the far ends of its Rf (10k), the h2-bar Ra (10k) and L2.y2.h2 (w = -2, 5k).
    x = data.scale(data.load().features, model.scaling)
    positions = pos.build(model.network, model.masks)
    ideal = circuit.ideal_params(positions)
    off = nw.forward(model.network, x).z[:, 1] < -0.1
    assert off.any()
    vos = {**ideal.vos, "L1.h2": 0.0035, "L2.h2bar": -0.001, "L2.y2": 0.002}
    params = dataclasses.replace(ideal, vos=vos)
    h_off = 0.25 * 0.0035 + 0.25 * -0.001 + 0.5 * 0.002
    nodes = circuit.simulate(positions, params, x[off])
    np.testing.assert_allclose(nodes.h[:, 1], h_off, rtol=0, atol=1e-15)
    assert np.all(nodes.z[:, 1] < h_off)
    # Matched inverter: h2-bar = -h2 + 2 Vos(h2bar).
    np.testing.assert_allclose(nodes.hbar[:, 1], -h_off - 0.002, rtol=0, atol=1e-15)
