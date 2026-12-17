"""C0 analysis: each channel's gain and offset onto ADS #3 A3, and the checks (Q11, roadmap 3.6).

All 12 inputs read the same node, so for each fitted take the per-channel means are
the same voltage seen by 12 channels. Each channel k gets a straight line
A3 = gain_k x V_k + offset_k through its 18 points (9 levels up and down); A3 itself
is gain 1, offset 0 by definition (Q11: relative to ADS #3 A3). Supply drift moves
every channel and A3 together, so it cancels; what doesn't cancel shows up in the
up-down difference.

Roadmap checks (owner, 2026-12-11):
- residuals: the largest |residual| at any point, per channel, <= RESIDUAL_LIMIT_MV;
- chips: the spread of the three chips' mean gains <= CHIP_GAIN_LIMIT_PCT.
DR-17 (owner, 2026-12-11): if only the chip check fails, the run still passes when ADS #2
and #3 agree within CHIP_GAIN_LIMIT_PCT and every chip's mean gain is within
STABILITY_LIMIT_PCT of the previous complete C0 run and of the pinned C0 file (DR-17
amendment, 2026-12-17; kiris.experiments.c0_rule).
Settle takes are recorded but never fitted (owner, 2026-12-11); their shift is reported.
The two holds (MEAS, JIG) are a diagnostic: noise per channel, and the tone frequency
that fits both round periods.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from kiris import runs
from kiris.convert import CHANNEL_NAMES, LSB_VOLTS, N_CHANNELS, REF_INDEX, FloatArray, IntArray
from kiris.experiments.c0 import Plan
from kiris.experiments.c0_rule import (
    CHIP_GAIN_LIMIT_PCT,
    STABILITY_LIMIT_PCT,
    ChipRule,
    chip_rule,
)
from kiris.rawdata import (
    IncompleteRunError,
    JigRun,
    MeasRun,
    load_jig_run,
    load_meas_run,
    read_metadata,
)

RESIDUAL_LIMIT_MV = 0.25
CHIPS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))  # Q10: ADS #1, #2, #3
JIG_NAMES = ("y1", "y2", "y3")  # JIG reads ADS #3 A0-A2 (Q7)
GAIN_SANITY = (0.98, 1.02)  # outside this, the channel is probably not on the harness
CLIP = (-32768, 32767)
TONE_SEARCH_HZ = (1.0, 500.0, 0.005)


@dataclass(frozen=True)
class HoldCheck:
    """Noise at a fixed code."""

    kind: str
    round_ms: float
    channels: list[str]
    sd_mv: list[float]
    sd_vs_ref_mv: list[float] | None  # MEAS only: k minus A3 in the same round
    peak_cycles_per_round: list[float]


@dataclass(frozen=True)
class C0Result:
    """Everything the C0 report quotes and the calibration file holds."""

    run_id: str
    sequence: list[int]
    ref_volts: list[float]  # A3 mean at each fitted point
    gain: list[float]
    offset_volts: list[float]
    residual_mv: list[list[float]]  # [point][channel]
    max_residual_mv: list[float]
    rms_residual_mv: list[float]
    residual_pass: list[bool]
    up_down_mv: list[list[float]]  # [level][channel], (k - A3) up minus down
    chip_gain: list[float]
    chip_spread_pct: float
    within_chip_spread_pct: list[float]
    chip_pass: bool  # the roadmap check alone
    chip_rule: ChipRule
    passed: bool
    settle_shift_mv: list[float]  # settle take minus fitted take, k - A3
    holds: list[HoldCheck]
    tone_hz: list[tuple[float, float]]  # candidate frequency, mismatch in Hz
    slow: int
    warnings: list[str]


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


def hold_check(kind: str, codes: IntArray, times: tuple[datetime, ...]) -> HoldCheck:
    """Noise and spectral peak per channel for one hold take."""
    volts = codes.astype(np.float64) * LSB_VOLTS
    meas = kind == "MEAS"
    vs_ref = (volts - volts[:, [REF_INDEX]]).std(axis=0, ddof=1) * 1e3 if meas else None
    return HoldCheck(
        kind=kind,
        round_ms=round_period(times) * 1e3,
        channels=list(CHANNEL_NAMES if meas else JIG_NAMES),
        sd_mv=[float(v) for v in volts.std(axis=0, ddof=1) * 1e3],
        sd_vs_ref_mv=[float(v) for v in vs_ref] if vs_ref is not None else None,
        peak_cycles_per_round=[peak(volts[:, i]) for i in range(volts.shape[1])],
    )


def fit_channels(means: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per channel, A3 = gain x V_k + offset over the points (rows); residuals in mV."""
    ref = means[:, REF_INDEX]
    gain = np.ones(N_CHANNELS)
    offset = np.zeros(N_CHANNELS)
    for k in range(N_CHANNELS):
        if k != REF_INDEX:
            gain[k], offset[k] = np.polyfit(means[:, k], ref, 1)
    residual = (means * gain + offset - ref[:, None]) * 1e3
    return gain, offset, residual


def chip_spreads(gain: FloatArray) -> tuple[FloatArray, float, list[float]]:
    """Mean gain per chip, spread between chips in %, and spread within each chip in %."""
    chip = np.array([np.mean(gain[list(c)]) for c in CHIPS])
    between = float((np.max(chip) - np.min(chip)) / np.mean(chip) * 100)
    within = [float((np.max(gain[list(c)]) - np.min(gain[list(c)])) * 100) for c in CHIPS]
    return chip, between, within


def _clipped(take: IntArray) -> bool:
    return bool((take <= CLIP[0]).any() or (take >= CLIP[1]).any())


def analyse(
    meas: MeasRun,
    jig: JigRun,
    plan: Plan,
    reference: tuple[str, list[float]] | None = None,
    pinned: tuple[str, list[float]] | None = None,
    accept_pin_shift: bool = False,
    accept_chip_shift: str | None = None,
) -> C0Result:
    """Fit all 12 channels against A3 and run the checks.

    `reference` is the previous complete C0 run's ID and chip gains, for DR-17;
    `pinned` is the pinned C0 file's name and chip gains (DR-17 amendment);
    `accept_pin_shift` is the owner's `c0 fit --accept-pin-shift`, never used by results;
    `accept_chip_shift` the reason given with `c0 fit --accept-chip-shift`.
    """
    if len(meas.takes) < plan.hold_take or not jig.takes:
        raise IncompleteRunError(f"{meas.meta['run_id']}: incomplete C0 run")
    settle = meas.takes[0 : plan.hold_take - 1 : 2]
    fitted = meas.takes[1 : plan.hold_take - 1 : 2]
    warnings: list[str] = []
    keep = [i for i, t in enumerate(fitted) if not (_clipped(t) or _clipped(settle[i]))]
    for i in sorted(set(range(len(fitted))) - set(keep)):
        warnings.append(f"point {i + 1} (code {plan.sequence[i]}) clipped: left out of the fit")
    means = np.array([t.mean(axis=0) for t in fitted]) * LSB_VOLTS
    gain, offset, residual_all = fit_channels(means[keep])
    residual = (means * gain + offset - means[:, [REF_INDEX]]) * 1e3
    max_res = np.abs(residual_all).max(axis=0)
    rel = (means - means[:, [REF_INDEX]]) * 1e3
    n = len(plan.levels)
    up_down = rel[:n] - rel[n:][::-1]
    settle_means = np.array([t.mean(axis=0) for t in settle]) * LSB_VOLTS
    settle_rel = (settle_means - settle_means[:, [REF_INDEX]]) * 1e3
    chip, between, within = chip_spreads(gain)
    residual_pass = [bool(v <= RESIDUAL_LIMIT_MV) for v in max_res]
    chip_pass = between <= CHIP_GAIN_LIMIT_PCT
    rule = chip_rule(chip, reference, pinned, accept_pin_shift, accept_chip_shift)
    for k in np.flatnonzero((gain < GAIN_SANITY[0]) | (gain > GAIN_SANITY[1])):
        warnings.append(f"{CHANNEL_NAMES[k]}: gain {gain[k]:.4f}, is it on the harness?")
    holds = [
        hold_check("MEAS", meas.takes[plan.hold_take - 1], meas.times[plan.hold_take - 1]),
        hold_check("JIG", jig.takes[0], jig.times[0]),
    ]
    observed = [(h.round_ms / 1e3, float(np.median(h.peak_cycles_per_round))) for h in holds]
    slow = meas.slow + jig.slow
    if slow:
        warnings.append(f"slow = {slow}: some conversions timed out or were polled")
    return C0Result(
        run_id=str(meas.meta["run_id"]),
        sequence=list(plan.sequence),
        ref_volts=[float(v) for v in means[:, REF_INDEX]],
        gain=[float(v) for v in gain],
        offset_volts=[float(v) for v in offset],
        residual_mv=[[float(v) for v in row] for row in residual],
        max_residual_mv=[float(v) for v in max_res],
        rms_residual_mv=[float(v) for v in np.sqrt((residual_all**2).mean(axis=0))],
        residual_pass=residual_pass,
        up_down_mv=[[float(v) for v in row] for row in up_down],
        chip_gain=[float(v) for v in chip],
        chip_spread_pct=between,
        within_chip_spread_pct=within,
        chip_pass=chip_pass,
        chip_rule=rule,
        passed=all(residual_pass) and rule.rule is not None and not warnings_block(warnings),
        settle_shift_mv=[float(v) for v in (settle_rel - rel).mean(axis=0)],
        holds=holds,
        tone_hz=tone_candidates(observed),
        slow=slow,
        warnings=warnings,
    )


def warnings_block(warnings: list[str]) -> bool:
    """A channel off the harness or a clipped point means the run can't be a calibration."""
    return any("harness" in w or "clipped" in w for w in warnings)


def calibration_doc(result: C0Result, kiris_git: str, created: str) -> dict[str, object]:
    """The data/calibration/C0/<run_id>.json document (kiris.calibration)."""
    return {
        "kind": "C0",
        "run_id": result.run_id,
        "raw_run": f"data/raw/{result.run_id}",
        "created": created,
        "kiris_git": kiris_git,
        "reference": "ADS #3 A3 (ref): volts = gain x code x 125 uV + offset_volts",
        "channels": list(CHANNEL_NAMES),
        "gain": result.gain,
        "offset_volts": result.offset_volts,
        "max_residual_mv": result.max_residual_mv,
        "rms_residual_mv": result.rms_residual_mv,
        "chip_gain": result.chip_gain,
        "chip_spread_pct": result.chip_spread_pct,
        "chip_rule": result.chip_rule.rule,
        "other_chips_spread_pct": result.chip_rule.others_spread_pct,
        "reference_run": result.chip_rule.reference_run,
        "chip_gain_change_pct": result.chip_rule.change_pct,
        "pinned_run": result.chip_rule.pinned_run,
        "pinned_chip_gain_change_pct": result.chip_rule.pinned_change_pct,
        "pin_shift_accepted": result.chip_rule.pin_shift_accepted,
        "chip_shift_accepted": result.chip_rule.chip_shift_accepted,
        "criteria": {
            "max_residual_mv": RESIDUAL_LIMIT_MV,
            "chip_gain_spread_pct": CHIP_GAIN_LIMIT_PCT,
            "dr17_stability_pct": STABILITY_LIMIT_PCT,
        },
        "passed": result.passed,
    }


def load(folder: Path) -> tuple[MeasRun, JigRun, Plan]:
    """A C0 run folder: meas.csv, jig.csv and plan.json, all cross-checked."""
    meta = read_metadata(folder)
    if runs.stopped_early(meta) and not (folder / "jig.csv").is_file():
        raise IncompleteRunError(f"{folder.name}: stopped before the JIG hold")
    return (
        load_meas_run(folder),
        load_jig_run(folder),
        Plan.from_json((folder / "plan.json").read_text()),
    )
