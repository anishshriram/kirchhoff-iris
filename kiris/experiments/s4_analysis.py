"""Pure checks on simulated traces for S4 (Q14; owner-approved gate numbers, 2026-12-12).

Gate (owner, plan question 2):
- sharp kink: in DC, h within KINK_LIMIT_MV of the model max(V_lin, h_off) everywhere;
- headroom (DR-6): at the largest h, h within HEADROOM_H_LIMIT_MV of V_lin and the
  hidden op-amp's output at least HEADROOM_RAIL_V below 5V;
- recovery: within SETTLE_TOL_MV of the final value in at most SETTLE_LIMIT_S;
- signal nodes (DR-6: x, x-bar, h, h-bar, y) within SIGNAL_RANGE_V absolute.

Transient results come on LTspice's uneven time grid, so averages are time-weighted.
"""

import numpy as np

from kiris.convert import FloatArray

KINK_LIMIT_MV = 0.5
HEADROOM_H_LIMIT_MV = 0.1
HEADROOM_RAIL_V = 0.2
SETTLE_TOL_MV = 0.1
SETTLE_LIMIT_S = 1e-3
SIGNAL_RANGE_V = (1.0, 4.0)  # Q3, DR-6


def max_abs_mv(a: FloatArray, b: FloatArray) -> float:
    """The largest |a - b|, in mV."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) * 1e3)


def _window(t: FloatArray, v: FloatArray, t0: float, t1: float) -> tuple[FloatArray, FloatArray]:
    """Samples in [t0, t1], with the ends interpolated in so the window is exact."""
    if not t0 < t1 or t0 < t[0] or t1 > t[-1]:
        raise ValueError(f"window {t0}-{t1} s is outside the trace {t[0]}-{t[-1]} s")
    inside = (t > t0) & (t < t1)
    tw = np.concatenate([[t0], t[inside], [t1]])
    return tw, np.interp(tw, t, v)


def time_mean(t: FloatArray, v: FloatArray, t0: float, t1: float) -> float:
    """The time-weighted mean of v over [t0, t1] (trapezoids)."""
    tw, vw = _window(t, v, t0, t1)
    return float(np.sum((vw[1:] + vw[:-1]) * np.diff(tw)) / 2 / (t1 - t0))


def peak_to_peak_mv(t: FloatArray, v: FloatArray, t0: float, t1: float) -> float:
    """max - min of v over [t0, t1], in mV."""
    _, vw = _window(t, v, t0, t1)
    return float((np.max(vw) - np.min(vw)) * 1e3)


def settle_time(
    t: FloatArray, v: FloatArray, t_step: float, t_end: float, tol_v: float, final: float
) -> float:
    """Seconds from t_step until v stays within tol_v of `final` up to t_end.

    Returns the whole hold (t_end - t_step) if v is still outside at t_end.
    """
    tw, vw = _window(t, v, t_step, t_end)
    outside = np.abs(vw - final) > tol_v
    if outside[-1]:
        return t_end - t_step
    if not outside.any():
        return 0.0
    last = int(np.flatnonzero(outside)[-1])
    # Interpolate the crossing between the last sample outside and the next one.
    a, b = abs(vw[last] - final), abs(vw[last + 1] - final)
    frac = (a - tol_v) / (a - b) if a != b else 1.0
    return float(tw[last] + frac * (tw[last + 1] - tw[last]) - t_step)


def overshoot_mv(
    t: FloatArray, v: FloatArray, t0: float, t1: float, final: float, rising: bool
) -> float:
    """How far v goes past `final` in the step's direction over [t0, t1], in mV (>= 0)."""
    _, vw = _window(t, v, t0, t1)
    past = (vw - final) if rising else (final - vw)
    return float(max(np.max(past), 0.0) * 1e3)


def in_range(v_abs: FloatArray, lo_hi: tuple[float, float] = SIGNAL_RANGE_V) -> bool:
    """Whether every absolute voltage lies within lo_hi (V)."""
    return bool(np.all((v_abs >= lo_hi[0]) & (v_abs <= lo_hi[1])))


def ideal_rectified_mean(v_lin: FloatArray, amp: float, h_off: float, n: int = 4096) -> FloatArray:
    """Mean of max(V_lin + amp sin(phase), h_off) over a cycle, for each V_lin.

    What an ideal rectifier does to a tone of amplitude `amp` riding on V_lin: the
    reference for analysis C (the knee a tone alone would make).
    """
    phase = np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)
    v = np.asarray(v_lin, dtype=np.float64)[:, None] + amp * phase[None, :]
    out: FloatArray = np.maximum(v, h_off).mean(axis=1)
    return out


def equivalent_swept_x(x: FloatArray, rest: FloatArray, swept: int, ohms: FloatArray) -> FloatArray:
    """The swept input that gives each point's V_lin with the others at `rest`.

    x (N, k) are measured inputs, ohms (k,) the weight resistors. V_lin is linear in
    x / R, so x_eff = x_s + R_s * sum_j (x_j - rest_j) / R_j over the others.
    """
    x = np.atleast_2d(x)
    others = [j for j in range(x.shape[1]) if j != swept]
    shift = sum((x[:, j] - rest[j]) / ohms[j] for j in others)
    out: FloatArray = x[:, swept] + ohms[swept] * shift
    return out
