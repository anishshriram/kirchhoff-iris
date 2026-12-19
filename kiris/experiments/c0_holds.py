"""C0 hold diagnostics: noise per channel and the tone on the DAC output (Q11, E1a).

A MEAS hold and a JIG hold at one DAC code have different round periods, so a tone
aliases to a different frequency in each; the frequency that fits both is reported.
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from kiris.convert import LSB_VOLTS, FloatArray, IntArray
from kiris.experiments import c0_layout
from kiris.experiments.c0_layout import Geometry, relative

JIG_NAMES = ("y1", "y2", "y3")  # JIG reads ADS #3 A0-A2 (Q7)
TONE_SEARCH_HZ = (1.0, 500.0, 0.005)


@dataclass(frozen=True)
class HoldCheck:
    """Noise at a fixed code."""

    kind: str
    round_ms: float
    channels: list[str]
    sd_mv: list[float]
    sd_vs_ref_mv: list[float] | None  # MEAS only: k minus its anchor in the same round
    peak_cycles_per_round: list[float]


def alias(f_hz: FloatArray, period_s: float) -> FloatArray:
    """Where tones land when sampled once per period_s, in cycles per sample (0-0.5)."""
    x = np.mod(f_hz * period_s, 1.0)
    result: FloatArray = np.minimum(x, 1.0 - x)
    return result


def tone_candidates(observed: list[tuple[float, float]], top: int = 3) -> list[tuple[float, float]]:
    """Frequencies that alias to every (period_s, cycles per round) pair; best first."""
    lo, hi, step = TONE_SEARCH_HZ
    f = np.arange(lo, hi, step)
    mismatch = np.zeros_like(f)
    for period, a in observed:
        mismatch += np.abs(alias(f, period) - a) / period
    picked: list[tuple[float, float]] = []
    for i in np.argsort(mismatch):
        if all(abs(f[i] - g) > 0.5 for g, _m in picked):
            picked.append((round(float(f[i]), 2), round(float(mismatch[i]), 3)))
        if len(picked) == top:
            break
    return picked


def peak(signal: FloatArray) -> float:
    """Strongest component in cycles per round (detrended, Hann window, zero-padded)."""
    n = np.arange(len(signal))
    flat = signal - np.polyval(np.polyfit(n, signal, 1), n)
    spectrum = np.abs(np.fft.rfft(flat * np.hanning(len(flat)), 16384))
    freqs = np.fft.rfftfreq(16384)
    usable = freqs > 0.02  # below this is drift, not a tone
    return float(freqs[usable][np.argmax(spectrum[usable])])


def round_period(times: tuple[datetime, ...]) -> float:
    """Seconds per round: a line through the receive times (USB framing jitters each one)."""
    t = np.array([(x - times[0]).total_seconds() for x in times])
    return float(np.polyfit(np.arange(len(t)), t, 1)[0])


def hold_check(
    kind: str, codes: IntArray, times: tuple[datetime, ...], geo: Geometry = c0_layout.SE3
) -> HoldCheck:
    """Noise and spectral peak per channel for one hold take."""
    volts = codes.astype(np.float64) * LSB_VOLTS
    meas = kind == "MEAS"
    vs_ref = relative(volts, geo).std(axis=0, ddof=1) if meas else None
    return HoldCheck(
        kind=kind,
        round_ms=round_period(times) * 1e3,
        channels=list(geo.layout.names if meas else JIG_NAMES),
        sd_mv=[float(v) for v in volts.std(axis=0, ddof=1) * 1e3],
        sd_vs_ref_mv=[float(v) for v in vs_ref] if vs_ref is not None else None,
        peak_cycles_per_round=[peak(volts[:, i]) for i in range(volts.shape[1])],
    )
