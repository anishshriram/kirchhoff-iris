"""S4: the checks on simulated traces and the gate."""

import numpy as np
import pytest

from kiris.experiments import s4_analysis as sa
from kiris.experiments import s4_bench, s4_l1, s4_report


def test_time_mean_is_time_weighted() -> None:
    t = np.array([0.0, 0.1, 1.0])
    v = np.array([0.0, 0.0, 1.0])
    # v ramps 0 -> 1 between 0.1 and 1.0: the mean over [0, 1] is 0.45
    assert sa.time_mean(t, v, 0.0, 1.0) == pytest.approx(0.45)
    with pytest.raises(ValueError):
        sa.time_mean(t, v, 0.5, 2.0)


def test_settle_time_and_overshoot() -> None:
    t = np.linspace(0, 1e-3, 1001)
    v = 1.0 - np.exp(-t / 1e-5)  # tau 10 us: within 0.1 mV of 1 V after ~92 us
    settle = sa.settle_time(t, v, 0.0, 1e-3, 1e-4, 1.0)
    assert settle == pytest.approx(1e-5 * np.log(1e4), rel=0.02)
    assert sa.overshoot_mv(t, v, 0.0, 1e-3, 1.0, rising=True) == pytest.approx(0.0, abs=1e-9)
    ring = 1.0 + 0.01 * np.exp(-t / 1e-4) * np.sin(2 * np.pi * 1e4 * t)
    assert sa.overshoot_mv(t, ring, 0.0, 1e-3, 1.0, rising=True) > 5.0
    stuck = np.zeros_like(t)
    assert sa.settle_time(t, stuck, 0.0, 1e-3, 1e-4, 1.0) == pytest.approx(1e-3)


def test_peak_to_peak_and_range() -> None:
    t = np.linspace(0, 1, 101)
    assert sa.peak_to_peak_mv(t, 0.002 * np.sin(2 * np.pi * t), 0, 1) == pytest.approx(
        4.0, rel=1e-3
    )
    assert sa.in_range(np.array([1.0, 2.5, 4.0]))
    assert not sa.in_range(np.array([0.99, 2.5]))


def test_ideal_rectified_mean() -> None:
    v_lin = np.array([-1.0, 0.0, 1.0])
    got = sa.ideal_rectified_mean(v_lin, 0.035, 0.0)
    # far off: 0; at the kink: amp / pi; far on: v_lin (the tone averages out)
    np.testing.assert_allclose(got, [0.0, 0.035 / np.pi, 1.0], atol=1e-6)


def test_equivalent_swept_x() -> None:
    ohms = np.array([10e3, 20e3, 5e3])
    rest = np.array([0.0, 0.1, -0.2])
    x = np.array([[0.3, 0.12, -0.21]])
    got = sa.equivalent_swept_x(x, rest, 0, ohms)
    # same sum of x / R as the point, with x2 and x3 at rest
    assert got[0] / ohms[0] + rest[1] / ohms[1] + rest[2] / ohms[2] == pytest.approx(
        (x[0] / ohms).sum()
    )


def _results(
    kink_mv: float = 0.04, h_err_mv: float = 0.04, out_max: float = 4.55, settle_us: float = 20.0
) -> tuple[s4_bench.BenchResults, s4_l1.L1Results]:
    z = np.zeros(1)
    sweep = s4_bench.Sweep("run", "x1", z, z, z, z, z, kink_mv, 0.0, 0.0, -0.44, -0.43)
    bench = s4_bench.BenchResults(s4_bench.Trim(3.3, 0.0, 3.3, 3.3), [sweep], [], [], 3.3)
    flowers = s4_l1.Flowers(
        z, z, z, kink_mv, 0, h_err_mv, out_max, 5.0 - out_max, {"h2": (2.5, 3.99)}
    )
    recovery = s4_l1.Recovery(["a", "b"], {"h2": [settle_us]}, {"h2": [0.0]}, z, {})
    inverter = s4_l1.Inverter("x4bar", 5e3, -1.0, 0.0, 0.0, (1.5, 3.5), z, z)
    return bench, s4_l1.L1Results(flowers, recovery, inverter)


def test_gate_passes_and_fails_on_each_criterion() -> None:
    assert all(c.ok for c in s4_report.gate(*_results()))
    for kwargs, failing in (
        ({"kink_mv": 0.6}, "kink"),
        ({"h_err_mv": -0.2}, "headroom: |h"),
        ({"out_max": 4.85}, "headroom: 5V"),
        ({"settle_us": 1500.0}, "recovery"),
    ):
        bad = [c.name for c in s4_report.gate(*_results(**kwargs)) if not c.ok]
        assert len(bad) == 1 and bad[0].startswith(failing), (kwargs, bad)
