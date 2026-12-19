"""DR-29 channel layouts: the D line's wire order, node order, and the protocol around them."""

import numpy as np
import pytest

from kiris import channels, protocol, runs
from kiris.convert import IDENTITY, LSB_VOLTS, Calibration, network_units, ref_volts

# Owner, 2026-12-17: node order for run files; wire order as the D line sends it.
NODE_ORDER = "x1 x2 x3 x4 h1 h2 h3 h4 y1 y2 y3 spare ref_1 ref_2 ref_3 ref_4"
WIRE_ORDER = "x1 x2 x3 h1 h2 h3 y1 y2 y3 x4 h4 spare ref_1 ref_2 ref_3 ref_4"


def test_diff4_node_and_wire_order() -> None:
    lay = channels.DIFF4
    assert " ".join(lay.names) == NODE_ORDER and lay.width == 16
    assert " ".join(lay.names[i] for i in lay.wire) == WIRE_ORDER
    # DR-29 map: ADS #1 x1 x2 x3, #2 h1 h2 h3, #3 y1 y2 y3, #4 x4 h4 spare, ref on A3.
    place = {n: (lay.chip[i], lay.slot[i]) for i, n in enumerate(lay.names)}
    assert place["x4"] == (3, 0) and place["h4"] == (3, 1) and place["spare"] == (3, 2)
    assert place["h3"] == (1, 2) and place["y1"] == (2, 0)
    assert [place[f"ref_{c}"] for c in range(1, 5)] == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_se3_is_the_q10_order_on_the_wire() -> None:
    lay = channels.SE3
    assert " ".join(lay.names) == " ".join([*NODE_ORDER.split()[:11], "ref"])
    assert lay.wire == tuple(range(12))
    assert lay.chip == tuple(i // 4 for i in range(12)) and lay.slot == tuple(
        i % 4 for i in range(12)
    )


@pytest.mark.parametrize("lay", [channels.SE3, channels.DIFF4])
def test_wire_and_node_order_round_trip(lay: channels.Layout) -> None:
    wire = np.arange(3 * lay.width).reshape(3, lay.width)
    node = channels.wire_to_node(wire, lay)
    assert np.array_equal(channels.node_to_wire(node, lay), wire)
    # Each code lands in the column of the name it was sent under.
    names = [lay.names[i] for i in lay.wire]
    for k, name in enumerate(names):
        assert np.array_equal(node[:, lay.index(name)], wire[:, k])
    with pytest.raises(ValueError, match="codes"):
        channels.wire_to_node(np.zeros((1, lay.width + 1)), lay)


def test_layout_lookup() -> None:
    assert channels.layout(None) is channels.SE3
    assert channels.layout("diff4") is channels.DIFF4
    assert channels.WIDTHS == {12: channels.SE3, 16: channels.DIFF4}
    with pytest.raises(ValueError, match="unknown ADC layout"):
        channels.layout("diff3")


def test_d_lines_of_12_or_16_codes() -> None:
    for n in (12, 16):
        reply = protocol.parse_line("D " + " ".join(str(-k) for k in range(n)))
        assert isinstance(reply, protocol.Round) and len(reply.codes) == n
    for n in (11, 13, 15, 17):
        assert isinstance(protocol.parse_line("D " + " 1" * n), protocol.Unknown)
    assert isinstance(protocol.parse_line("J" + " 1" * 16), protocol.Unknown)


def test_ver_names_the_layout() -> None:
    old = protocol.parse_line("VER kirchhoff_iris aef6a65 gain=1 sps=128 dac_mux=0,1,4,5,6")
    new = protocol.parse_line(
        "VER kirchhoff_iris 1234567 gain=1 sps=128 dac_mux=0,1,4,5,6 adc=diff4"
    )
    assert isinstance(old, protocol.Version) and old.layout is channels.SE3
    assert isinstance(new, protocol.Version) and new.layout is channels.DIFF4
    assert runs.adc_settings(new, 4)["mode"] == "diff4"
    assert runs.se3_only(old, "c0") is None
    assert "diff4" in (runs.se3_only(new, "c0") or "")


def test_metadata_adc_mode() -> None:
    base = {"gain": "GAIN_ONE", "sps": 128, "n_avg": 4}
    meta = {
        "run_id": "E1_2026-12-18T10-00",
        "experiment": "E1",
        "date": "2026-12-18T10:00:00-05:00",
        "kiris_git": "1234567",
        "firmware_git": "1234567",
        "placement_version": None,
        "calibration_version": None,
        "boards_present": ["IO"],
        "power": "charger",
        "settle_ms": 5,
        "notes": "",
        "firmware_ver": "VER",
        "firmware_matches_repo": None,
        "fake": False,
    }
    for adc in (base, {**base, "mode": "se3"}, {**base, "mode": "diff4"}):
        assert runs.validate({**meta, "adc": adc}) == []
    assert runs.validate({**meta, "adc": {**base, "mode": "diff3"}}) != []


def test_diff4_codes_are_node_minus_ref() -> None:
    codes = np.zeros((2, 16), dtype=np.int64)
    codes[:, :11] = np.arange(11) * 1000
    codes[:, 12:] = [20_000, 20_010, 19_990, 20_005]
    nodes = network_units(codes, channels.DIFF4)
    assert nodes.shape == (2, 11)
    assert np.allclose(nodes[0], np.arange(11) * 1000 * LSB_VOLTS)
    assert np.allclose(ref_volts(codes, channels.DIFF4)[0], np.array(codes[0, 12:]) * LSB_VOLTS)
    se3 = np.full((1, 12), 20_000)
    assert ref_volts(se3, channels.SE3).shape == (1, 1)
    assert np.allclose(network_units(se3, channels.SE3), 0.0)
    with pytest.raises(ValueError, match="se3 calibration can't convert diff4"):
        network_units(codes, channels.DIFF4, IDENTITY)
    # A diff4 calibration applies per channel, in node order (DR-29 C0).
    shifted = Calibration((1.0,) * 16, (1e-3,) * 16, "diff4")
    assert np.allclose(network_units(codes, channels.DIFF4, shifted), nodes + 1e-3)
    with pytest.raises(ValueError, match="16 gains"):
        Calibration((1.0,) * 12, (0.0,) * 12, "diff4")
