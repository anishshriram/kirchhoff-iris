"""Raw ADC codes to volts, ref normalisation, the jig ratio, and input volts to DAC codes.

AGENTS.md hard rule 3: raw data stays in raw codes and is converted only here.
Q10: every channel runs at GAIN_ONE, 125 uV per count, in the channel order
x1-x4, h1-h4, y1-y3, ref. Q11 C0 gives each channel a gain and an offset relative
to ADS #3 A3; until C0 exists the identity calibration is used. Network units are
volts relative to ref (Q3), so a reading becomes a network value by subtracting the
ref channel. Q7: the jig ratio R_test / R_gold = (mid - bot) / (top - mid), in which
ADC gain error and supply drift cancel.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kiris.network import HIDDEN_NAMES, INPUT_NAMES, OUTPUT_NAMES
from kiris.protocol import DAC_MAX

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

LSB_VOLTS = 4.096 / 32768  # Q10: GAIN_ONE is +-4.096 V over 16 bits = 125 uV
DAC_STEPS = 4096  # MCP4725: 12 bits, output = VCC * code / 4096 (E1a checks it)
CHANNEL_NAMES: tuple[str, ...] = (*INPUT_NAMES, *HIDDEN_NAMES, *OUTPUT_NAMES, "ref")
N_CHANNELS = len(CHANNEL_NAMES)
REF_INDEX = CHANNEL_NAMES.index("ref")  # Q10: ADS #3 A3


@dataclass(frozen=True)
class Calibration:
    """Per-channel line fit volts = gain * (code * LSB) + offset (Q11 C0)."""

    gain: tuple[float, ...]
    offset_volts: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.gain) != N_CHANNELS or len(self.offset_volts) != N_CHANNELS:
            raise ValueError(f"calibration needs {N_CHANNELS} gains and offsets")


IDENTITY = Calibration(gain=(1.0,) * N_CHANNELS, offset_volts=(0.0,) * N_CHANNELS)


def codes_to_volts(codes: npt.ArrayLike) -> FloatArray:
    """Raw GAIN_ONE codes to volts, uncalibrated."""
    return np.asarray(codes, dtype=np.float64) * LSB_VOLTS


def calibrated_volts(codes: npt.ArrayLike, calibration: Calibration = IDENTITY) -> FloatArray:
    """Codes (..., 12) in Q10 order to calibrated absolute volts (..., 12)."""
    volts = codes_to_volts(codes)
    if volts.shape[-1] != N_CHANNELS:
        raise ValueError(f"expected {N_CHANNELS} channels, got shape {volts.shape}")
    result: FloatArray = volts * np.asarray(calibration.gain) + np.asarray(calibration.offset_volts)
    return result


def relative_to_ref(volts: npt.ArrayLike) -> FloatArray:
    """Absolute volts (..., 12) to network units (..., 11): each node minus ref (Q3)."""
    v = np.asarray(volts, dtype=np.float64)
    if v.shape[-1] != N_CHANNELS:
        raise ValueError(f"expected {N_CHANNELS} channels, got shape {v.shape}")
    return np.delete(v, REF_INDEX, axis=-1) - v[..., REF_INDEX : REF_INDEX + 1]


def jig_ratio(codes: npt.ArrayLike) -> FloatArray:
    """R_test / R_gold for jig rounds (..., 3) of top, mid, bottom codes (Q7)."""
    c = np.asarray(codes, dtype=np.float64)
    if c.shape[-1] != 3:
        raise ValueError(f"expected top, mid, bottom, got shape {c.shape}")
    top, mid, bot = c[..., 0], c[..., 1], c[..., 2]
    return np.asarray((mid - bot) / (top - mid), dtype=np.float64)


def volts_to_dac_codes(x: npt.ArrayLike, vcc: float = 5.0) -> IntArray:
    """Network inputs (volts from ref, ref = VCC / 2) to MCP4725 codes, rounded and clipped.

    Q8: +-1 V is about 1,640 codes. The input actually applied is whatever the row
    reads back (Q8), so rounding here is never an error source the model ignores.
    """
    volts = np.asarray(x, dtype=np.float64) + vcc / 2
    codes = np.rint(volts * DAC_STEPS / vcc)
    return np.clip(codes, 0, DAC_MAX).astype(np.int64)
