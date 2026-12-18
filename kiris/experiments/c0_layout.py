"""What C0 fits each channel onto, per ADC layout (Q11, DR-17, DR-29 C0 redesign).

- `se3` (Q11): every channel gets gain and offset onto ADS #3 A3 (ref). Chip means
  use each chip's four channels. DR-17 rule 3 compares the chip mean gains.
- `diff4` (DR-29): every differential channel gets gain and offset onto ADS #3
  A0-A3 (y1), the chip whose single-ended ref anchors the absolute scale. The four
  single-ended refs get an offset only, onto ADS #3 A3 (ref_3): the ref node is
  constant, so they are a cross-chip check, not used for signals. Chip means use
  each chip's three differential channels; DR-17 rule 3 compares every differential
  channel's gain ("carries over channel by channel").

The 0.25 mV residual limit applies to the channels in `gated`: all 12 for se3, the
12 differential channels for diff4 (the refs' residuals are reported).
"""

from dataclasses import dataclass

import numpy as np

from kiris import channels
from kiris.convert import FloatArray


@dataclass(frozen=True)
class Geometry:
    """Per node-order channel: its anchor, how it is fitted, and how chips group."""

    layout: channels.Layout
    anchor: tuple[int, ...]  # the column each channel is fitted onto (itself: an anchor)
    offset_only: tuple[bool, ...]
    gated: tuple[bool, ...]  # the residual limit applies
    chips: tuple[tuple[int, ...], ...]  # columns averaged into each chip's mean gain
    per_channel_stability: bool  # DR-17 rule 3 on channel gains, not chip means

    @property
    def stability_names(self) -> list[str]:
        """What DR-17 rule 3 compares: chips (ADS #n) or differential channels."""
        if not self.per_channel_stability:
            return [f"ADS #{i + 1}" for i in range(len(self.chips))]
        return [self.layout.names[k] for c in self.chips for k in c]

    def stability(self, gain: FloatArray, chip: FloatArray) -> list[float]:
        """The values DR-17 rule 3 holds steady between runs."""
        if not self.per_channel_stability:
            return [float(g) for g in chip]
        return [float(gain[k]) for c in self.chips for k in c]


def _se3() -> Geometry:
    lay = channels.SE3
    ref = lay.index("ref")
    n = lay.width
    chips = tuple(tuple(k for k in range(n) if lay.chip[k] == c) for c in range(3))
    return Geometry(lay, (ref,) * n, (False,) * n, (True,) * n, chips, False)


def _diff4() -> Geometry:
    lay = channels.DIFF4
    signal = lay.index("y1")  # DR-29: ADS #3 A0-A3
    ref = lay.index("ref_3")  # DR-29: ADS #3 A3, single-ended
    differential = tuple(s < 3 for s in lay.slot)
    anchor = tuple(signal if d else ref for d in differential)
    offset_only = tuple(not d for d in differential)
    chips = tuple(
        tuple(k for k in range(lay.width) if lay.chip[k] == c and differential[k])
        for c in range(channels.N_REFS)
    )
    return Geometry(lay, anchor, offset_only, differential, chips, True)


GEOMETRIES = {"se3": _se3(), "diff4": _diff4()}
SE3 = GEOMETRIES["se3"]


def geometry(layout: channels.Layout) -> Geometry:
    """The C0 geometry of a layout."""
    return GEOMETRIES[layout.name]


def fit_channels(
    means: FloatArray, geo: Geometry = SE3
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per channel, anchor = gain x V_k + offset over the points (rows); residuals in mV.

    Anchors are gain 1, offset 0; offset-only channels are gain 1.
    """
    n = means.shape[1]
    gain = np.ones(n)
    offset = np.zeros(n)
    for k in range(n):
        a = geo.anchor[k]
        if a == k:
            continue
        if geo.offset_only[k]:
            offset[k] = float(np.mean(means[:, a] - means[:, k]))
        else:
            gain[k], offset[k] = np.polyfit(means[:, k], means[:, a], 1)
    return gain, offset, residuals(means, gain, offset, geo)


def residuals(means: FloatArray, gain: FloatArray, offset: FloatArray, geo: Geometry) -> FloatArray:
    """Each channel's calibrated reading minus its anchor's, in mV, per point."""
    result: FloatArray = (means * gain + offset - means[:, list(geo.anchor)]) * 1e3
    return result


def relative(means: FloatArray, geo: Geometry) -> FloatArray:
    """Each channel minus its anchor, uncalibrated, in mV."""
    result: FloatArray = (means - means[:, list(geo.anchor)]) * 1e3
    return result


def chip_spreads(gain: FloatArray, geo: Geometry = SE3) -> tuple[FloatArray, float, list[float]]:
    """Mean gain per chip, spread between chips in %, and spread within each chip in %."""
    chip = np.array([np.mean(gain[list(c)]) for c in geo.chips])
    between = float((np.max(chip) - np.min(chip)) / np.mean(chip) * 100)
    within = [float((np.max(gain[list(c)]) - np.min(gain[list(c)])) * 100) for c in geo.chips]
    return chip, between, within
