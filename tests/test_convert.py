"""Raw code to volts, C0 calibration hook, ref normalisation, jig ratio, DAC codes."""

import numpy as np
import pytest

from kiris import convert as c


def test_gain_one_step_is_125_microvolts() -> None:
    assert pytest.approx(125e-6) == c.LSB_VOLTS
    assert c.codes_to_volts([0, 8000, -8, 32767]) == pytest.approx([0.0, 1.0, -0.001, 4.095875])


def test_channel_order_is_q10() -> None:
    assert c.CHANNEL_NAMES == (
        "x1",
        "x2",
        "x3",
        "x4",
        "h1",
        "h2",
        "h3",
        "h4",
        "y1",
        "y2",
        "y3",
        "ref",
    )
    assert c.REF_INDEX == 11


def test_identity_calibration() -> None:
    codes = np.arange(12) * 1000
    assert c.calibrated_volts(codes) == pytest.approx(codes * 125e-6)


def test_calibration_applies_gain_then_offset_per_channel() -> None:
    gain = (1.0,) * 11 + (1.001,)
    offset = (0.002,) + (0.0,) * 11
    cal = c.Calibration(gain=gain, offset_volts=offset)
    volts = c.calibrated_volts(np.full((2, 12), 20000), cal)
    assert volts[:, 0] == pytest.approx(2.5 + 0.002)
    assert volts[:, 11] == pytest.approx(2.5 * 1.001)
    assert volts[:, 5] == pytest.approx(2.5)


def test_calibration_needs_twelve_channels() -> None:
    with pytest.raises(ValueError):
        c.Calibration(gain=(1.0,) * 11, offset_volts=(0.0,) * 12)
    with pytest.raises(ValueError):
        c.calibrated_volts(np.zeros(11))


def test_relative_to_ref_subtracts_the_ref_channel() -> None:
    volts = np.array([[2.0, 3.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 3.5, 1.5, 2.5, 2.5], [2.48] * 12])
    nodes = c.relative_to_ref(volts)
    assert nodes.shape == (2, 11)
    assert nodes[0, :2] == pytest.approx([-0.5, 0.5])
    assert nodes[0, 8:] == pytest.approx([1.0, -1.0, 0.0])
    assert nodes[1] == pytest.approx(np.zeros(11))


def test_jig_ratio_is_r_test_over_r_gold() -> None:
    # 3.0 V across gold 9,965 + test 10,000, bottom node offset -13 counts (cancels)
    top, gold, test, ground = 3.0 / c.LSB_VOLTS, 9965.0, 10_000.0, -13.0
    mid = top * test / (gold + test)
    ratio = c.jig_ratio(np.array([[top + ground, mid + ground, ground]]))
    assert ratio[0] == pytest.approx(test / gold, rel=1e-12)
    with pytest.raises(ValueError):
        c.jig_ratio(np.zeros((2, 2)))


def test_volts_to_dac_codes() -> None:
    codes = c.volts_to_dac_codes(np.array([0.0, 1.0, -1.0, 10.0, -10.0]))
    assert codes.tolist() == [2048, 2867, 1229, 4095, 0]  # Q8: +-1 V is about 1,640 codes
