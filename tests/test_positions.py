"""Position IDs (Q12) and the Q6 sign convention for every resistor."""

import numpy as np
import pytest

from kiris import paths
from kiris import positions as pos
from kiris import weights_file as wf
from kiris.network import Network


def _net(
    w1: dict[tuple[int, int], float] | None = None,
    b1: dict[int, float] | None = None,
    w2: dict[tuple[int, int], float] | None = None,
    b2: dict[int, float] | None = None,
) -> tuple[Network, wf.Masks]:
    """A mostly-zero network with the given entries, and masks that match its zeros."""
    a1, c1, a2, c2 = np.zeros((4, 4)), np.zeros(4), np.zeros((3, 4)), np.zeros(3)
    for arr, entries in ((a1, w1), (c1, b1), (a2, w2), (c2, b2)):
        for idx, v in (entries or {}).items():
            arr[idx] = v
    net = Network(w1=a1, b1=c1, w2=a2, b2=c2)
    return net, wf.Masks(w1=a1 != 0, b1=c1 != 0, w2=a2 != 0, b2=c2 != 0)


def _by_id(network: Network, masks: wf.Masks) -> dict[str, pos.Position]:
    return {p.id: p for p in pos.build(network, masks)}


@pytest.fixture(scope="module")
def trained() -> dict[str, pos.Position]:
    model = wf.load(paths.WEIGHTS_JSON)
    return _by_id(model.network, model.masks)


def test_format_and_parse_round_trip() -> None:
    assert pos.format_position_id("L1", "h2", "x3bar") == "L1.h2.x3bar"
    assert pos.parse_position_id("L1.h2.bias") == ("L1", "h2", "bias")
    assert pos.parse_position_id("L2.y1.h4") == ("L2", "y1", "h4")
    for pid in pos.VALID_IDS:
        assert pos.format_position_id(*pos.parse_position_id(pid)) == pid


@pytest.mark.parametrize(
    "pid",
    [
        "L3.h1.x1",  # no such board
        "L1.h5.x1",  # no such neuron
        "L1.y1.h1",  # outputs live on L2
        "L2.h1.x1",  # hidden neurons live on L1
        "L1.h1.h1",  # L1 weights come from the x rows
        "L2.y1.x1",  # L2 weights come from the h rows
        "L1.x1bar.bias",  # inverters have no bias
        "L1.h1.ra",  # neurons have Rf, not Ra/Rb
        "L1.h1.x1.extra",
        "l1.h1.x1",
        "",
    ],
)
def test_bad_ids_rejected(pid: str) -> None:
    with pytest.raises(ValueError):
        pos.parse_position_id(pid)


def test_valid_id_count() -> None:
    # Per neuron: Rf, bias, and each row normal or inverted. Per inverter: Ra, Rb.
    assert len(pos.VALID_IDS) == 4 * (2 + 8) + 3 * (2 + 8) + 8 * 2


def test_sign_convention_lines() -> None:
    assert pos.weight_line("x3", 0.5) == "x3bar"  # Q6: w > 0 -> inverted row
    assert pos.weight_line("h2", -0.5) == "h2"  # Q6: w < 0 -> normal row
    assert pos.bias_line(0.3) == pos.GND  # Q6: b > 0 -> GND
    assert pos.bias_line(-0.3) == pos.FIVE_V  # Q6: b < 0 -> 5V
    with pytest.raises(ValueError):
        pos.weight_line("x1", 0.0)
    with pytest.raises(ValueError):
        pos.bias_line(0.0)


def test_weight_positive() -> None:
    p = _by_id(*_net(w1={(1, 2): 0.5}))["L1.h2.x3bar"]
    assert (p.role, p.source, p.opamp) == (pos.Role.WEIGHT, "x3bar", "L1.h2")
    assert p.ideal_ohms == pytest.approx(20_000.0)


def test_weight_negative() -> None:
    p = _by_id(*_net(w2={(0, 3): -2.0}))["L2.y1.h4"]
    assert (p.role, p.source, p.opamp) == (pos.Role.WEIGHT, "h4", "L2.y1")
    assert p.ideal_ohms == pytest.approx(5_000.0)


def test_bias_positive() -> None:
    p = _by_id(*_net(b1={0: 0.4}))["L1.h1.bias"]
    assert (p.role, p.source) == (pos.Role.BIAS, pos.GND)
    assert p.ideal_ohms == pytest.approx(62_500.0)  # 25k / 0.4


def test_bias_negative() -> None:
    p = _by_id(*_net(b2={2: -0.05}))["L2.y3.bias"]
    assert (p.role, p.source) == (pos.Role.BIAS, pos.FIVE_V)
    assert p.ideal_ohms == pytest.approx(500_000.0)  # 25k / 0.05, the Q4 limit


def test_fixed_parts_always_present() -> None:
    ids = _by_id(*_net())
    assert len(ids) == 7 + 8 * 2  # 7 Rf and 8 inverter pairs, no weights or biases
    rb = ids["L1.x2bar.rb"]
    assert (rb.role, rb.source, rb.ideal_ohms) == (pos.Role.FEEDBACK, "x2bar", 10_000.0)
    ra = ids["L2.h3bar.ra"]
    assert (ra.role, ra.source, ra.ideal_ohms) == (pos.Role.INPUT, "h3", 10_000.0)
    rf = ids["L2.y1.rf"]
    assert (rf.role, rf.source, rf.ideal_ohms) == (pos.Role.FEEDBACK, "y1", 10_000.0)


def test_mask_must_match_zeros() -> None:
    net, masks = _net(w1={(0, 0): 0.5})
    bad = wf.Masks(w1=np.zeros((4, 4), dtype=bool), b1=masks.b1, w2=masks.w2, b2=masks.b2)
    with pytest.raises(ValueError):
        pos.build(net, bad)


def test_every_opamp_has_one_feedback_resistor(trained: dict[str, pos.Position]) -> None:
    feedback = [p.opamp for p in trained.values() if p.role == pos.Role.FEEDBACK]
    assert sorted(feedback) == sorted(pos.OPAMPS)
    assert len(pos.OPAMPS) == 15


def test_trained_network_positions(trained: dict[str, pos.Position]) -> None:
    def weight_and_bias(board: str) -> int:
        return sum(
            p.board == board and p.role in (pos.Role.WEIGHT, pos.Role.BIAS)
            for p in trained.values()
        )

    assert weight_and_bias("L1") == 16  # 20 positions, 3 weights and 1 bias pruned
    assert weight_and_bias("L2") == 13  # 15 positions, 2 weights pruned
    assert len(trained) == 29 + 7 + 16
    for pid in trained:
        pos.parse_position_id(pid)
    # Pruned: no part.
    assert {"L1.h1.x1", "L1.h1.x1bar", "L1.h2.bias", "L2.y1.h4", "L2.y1.h4bar"}.isdisjoint(trained)
    # w = +1.119 from x4 into h1 -> inverted row; w = -2 from h1 into y2 -> normal row.
    assert trained["L1.h1.x4bar"].ideal_ohms == pytest.approx(10_000 / 1.1192260036583006)
    assert trained["L2.y2.h1"].ideal_ohms == pytest.approx(5_000.0)
    assert trained["L2.y1.bias"].source == pos.FIVE_V  # b = -0.689
    assert trained["L1.h3.bias"].source == pos.GND  # b = +0.693
