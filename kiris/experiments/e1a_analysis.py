"""E1a analysis: DAC straightness and gain, and the mains check (roadmap 3.5, Q14 E1).

For each of the five DACs, a straight line volts = a + b x code is fitted over the
fine range (1.5-3.5 V). Reported: the implied VCC (b x 4096; ideal output is
VCC x code / 4096), residuals in DAC steps over the fine range and over every
unclipped coarse point, the reading at code 0, and the first-round settling shift
(E0 anomaly 2). Readings of 32767 are clipped (GAIN_ONE limit): listed, left out of
the fit, never dropped silently. No pass/fail is coded: "straight to within a few
DAC steps" is judged in the report.

ADS readings are uncalibrated until C0 exists (Q11), so absolute gain carries the
ADS gain error (about 0.1%); the summary records the calibration version used.

The mains check (owner, 2026-12-11, a diagnostic; E2 sets N) takes the hold at code
2048: RMS noise per x channel, the strongest frequencies in cycles per round, where
60 and 120 Hz alias at the measured round period, and the noise left after averaging
N = 4 and N = 20 rounds against the white-noise expectation.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import runs
from kiris.convert import LSB_VOLTS, FloatArray, IntArray
from kiris.experiments.e1a import Plan
from kiris.protocol import DAC_MUX_CHANNELS
from kiris.rawdata import (
    IncompleteRunError,
    JigRun,
    MeasRun,
    load_jig_run,
    load_meas_run,
    read_metadata,
)

CLIP_CODE = 32767
DAC_NAMES = ("x1", "x2", "x3", "x4", "spare")
MAINS_HZ = (60.0, 120.0)


@dataclass(frozen=True)
class DacFit:
    """One DAC's line fit and residuals."""

    name: str
    mux_channel: int
    slope_mv_per_code: float
    intercept_mv: float
    vcc_implied: float
    fine_max_steps: float
    fine_rms_steps: float
    coarse_max_steps: float
    zero_code_mv: float
    first_round_mv: float
    clipped_codes: list[int]
    points: list[tuple[int, float, float]]  # code, mean mV, residual in steps


@dataclass(frozen=True)
class MainsCheck:
    """Noise at a fixed code, per x channel."""

    round_ms: float
    sd_mv: list[float]
    peak_cycles_per_round: list[float]
    alias_cycles_per_round: dict[str, float]
    after_avg_mv: dict[str, list[float]]
    white_expectation_mv: dict[str, list[float]]


def alias(f_hz: float, period_s: float) -> float:
    """Where a tone at f_hz lands when sampled once per period_s, in cycles per sample."""
    x = (f_hz * period_s) % 1.0
    return min(x, 1.0 - x)


def fit_dac(
    name: str,
    channel: int,
    codes: list[int],
    rounds: list[IntArray],
    fine: tuple[int, ...],
) -> DacFit:
    """Line fit over the fine codes; residuals in DAC steps (one step = the fitted slope)."""
    clipped = [c for c, r in zip(codes, rounds, strict=True) if (r >= CLIP_CODE).any()]
    usable = [(c, r) for c, r in zip(codes, rounds, strict=True) if c not in clipped]
    code_arr = np.array([c for c, _r in usable], dtype=np.float64)
    volts = np.array([r.mean() * LSB_VOLTS for _c, r in usable])
    in_fine = np.isin(code_arr, fine)
    slope, intercept = np.polyfit(code_arr[in_fine], volts[in_fine], 1)
    steps = (volts - (intercept + slope * code_arr)) / slope
    zero = [r.mean() * LSB_VOLTS for c, r in usable if c == 0]
    settle = [(r[0] - r[1:].mean()) * LSB_VOLTS for _c, r in usable if len(r) > 1]
    return DacFit(
        name=name,
        mux_channel=channel,
        slope_mv_per_code=float(slope * 1e3),
        intercept_mv=float(intercept * 1e3),
        vcc_implied=float(slope * 4096),
        fine_max_steps=float(np.max(np.abs(steps[in_fine]))),
        fine_rms_steps=float(np.sqrt(np.mean(steps[in_fine] ** 2))),
        coarse_max_steps=float(np.max(np.abs(steps))),
        zero_code_mv=float(zero[0] * 1e3) if zero else float("nan"),
        first_round_mv=float(np.mean(settle) * 1e3) if settle else float("nan"),
        clipped_codes=clipped,
        points=[
            (int(c), float(v * 1e3), float(s))
            for c, v, s in zip(code_arr, volts, steps, strict=True)
        ],
    )


def _block_rms(x: FloatArray, n: int) -> float:
    blocks = x[: len(x) // n * n].reshape(-1, n).mean(axis=1)
    return float(np.std(blocks, ddof=1))


def mains_check(hold: IntArray, times_s: FloatArray) -> MainsCheck:
    """Noise, spectrum peaks and averaging on the hold take (x1-x4 = columns 0-3)."""
    # The median gap: the mean is just (last - first) / (n - 1), so one late first
    # line (63 ms in 14-59) skews the period and every alias position.
    period = float(np.median(np.diff(times_s)))
    volts = hold[:, :4].astype(np.float64) * LSB_VOLTS
    residual = volts - volts.mean(axis=0)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(residual))
    peaks = [float(freqs[1:][np.argmax(power[1:, i])]) for i in range(4)]
    sd = residual.std(axis=0, ddof=1)
    return MainsCheck(
        round_ms=period * 1e3,
        sd_mv=[float(v * 1e3) for v in sd],
        peak_cycles_per_round=peaks,
        alias_cycles_per_round={f"{f:.0f} Hz": alias(f, period) for f in MAINS_HZ},
        after_avg_mv={
            f"N={n}": [_block_rms(residual[:, i], n) * 1e3 for i in range(4)] for n in (4, 20)
        },
        white_expectation_mv={f"N={n}": [float(v / np.sqrt(n) * 1e3) for v in sd] for n in (4, 20)},
    )


@dataclass(frozen=True)
class E1aResult:
    """Everything the E1a report quotes."""

    run_id: str
    calibration_version: str | None
    dacs: list[DacFit]
    mains: MainsCheck
    slow: int
    warnings: list[str]


def analyse(meas: MeasRun, jig: JigRun, plan: Plan) -> E1aResult:
    """Fit all five DACs and run the mains check."""
    if len(meas.takes) < plan.hold_take or len(jig.takes) < len(plan.sweep):
        raise IncompleteRunError(f"{meas.meta['run_id']}: incomplete E1a run")
    sweep = meas.takes[: plan.hold_take - 1]
    settings = meas.settings[: plan.hold_take - 1]
    dacs = [
        fit_dac(
            DAC_NAMES[i],
            DAC_MUX_CHANNELS[i],
            [s[i] for s in settings],
            [t[:, i] for t in sweep],
            plan.fine,
        )
        for i in range(4)
    ]
    dacs.append(
        fit_dac(
            "spare", DAC_MUX_CHANNELS[4], list(jig.codes), [t[:, 0] for t in jig.takes], plan.fine
        )
    )
    hold_times = meas.times[plan.hold_take - 1]
    t0 = hold_times[0]
    times_s = np.array([(t - t0).total_seconds() for t in hold_times])
    warnings = [f"{d.name}: clipped at codes {d.clipped_codes}" for d in dacs if d.clipped_codes]
    if meas.slow or jig.slow:
        warnings.append(f"slow = {meas.slow + jig.slow}: some conversions were polled")
    return E1aResult(
        run_id=str(meas.meta["run_id"]),
        calibration_version=None,  # C0 not applied yet; the fit is on raw codes
        dacs=dacs,
        mains=mains_check(meas.takes[plan.hold_take - 1], times_s),
        slow=meas.slow + jig.slow,
        warnings=warnings,
    )


def load(folder: Path) -> tuple[MeasRun, JigRun, Plan]:
    """An E1a run folder: meas.csv, jig.csv and plan.json, all cross-checked."""
    meta = read_metadata(folder)
    if runs.stopped_early(meta) and not (folder / "jig.csv").is_file():
        raise IncompleteRunError(f"{folder.name}: stopped before the spare DAC sweep")
    return (
        load_meas_run(folder),
        load_jig_run(folder),
        Plan.from_json((folder / "plan.json").read_text()),
    )
