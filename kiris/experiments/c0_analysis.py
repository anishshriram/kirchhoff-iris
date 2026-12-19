"""C0 analysis: each channel's gain and offset onto its anchor, and the checks (Q11, roadmap 3.6).

All signal inputs read the same node, so for each fitted take the per-channel means
are the same voltage seen by every channel. Each channel k gets a straight line
anchor = gain_k x V_k + offset_k through its 18 points (9 levels up and down); the
anchor itself is gain 1, offset 0 by definition. se3 (Q11): the anchor is ADS #3 A3.
diff4 (DR-29): ADS #3 A0-A3 for the differential channels, ADS #3 A3 (offset only)
for the single-ended refs (kiris.experiments.c0_layout). Supply drift moves every
channel and the anchor together, so it cancels; what doesn't cancel shows up in the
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
that fits both round periods (kiris.experiments.c0_holds).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kiris import calibration, runs
from kiris.convert import LSB_VOLTS, IntArray
from kiris.experiments import c0_layout
from kiris.experiments.c0 import Plan
from kiris.experiments.c0_holds import HoldCheck, hold_check, tone_candidates
from kiris.experiments.c0_layout import chip_spreads, fit_channels, relative, residuals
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
# Owner, 2026-12-18: diff4's single-ended refs are reported, never failed; flag any over this.
UNGATED_FLAG_MV = 1.0
CHIPS = c0_layout.SE3.chips  # Q10: ADS #1, #2, #3 (se3)
GAIN_SANITY = (0.98, 1.02)  # outside this, the channel is probably not on the harness
CLIP = (-32768, 32767)
REFERENCE_TEXT = {
    "se3": "ADS #3 A3 (ref): volts = gain x code x 125 uV + offset_volts",
    "diff4": "ADS #3 A0-A3 for the differential channels (volts = node - ref), ADS #3 A3 "
    "for the single-ended refs (offset only): volts = gain x code x 125 uV + offset_volts",
}


@dataclass(frozen=True)
class C0Result:
    """Everything the C0 report quotes and the calibration file holds."""

    run_id: str
    adc: str  # the ADC layout (DR-29)
    channels: list[str]  # node order
    sequence: list[int]
    ref_volts: list[float]  # the signal anchor's mean at each fitted point (se3 A3, diff4 y1)
    gain: list[float]
    offset_volts: list[float]
    residual_mv: list[list[float]]  # [point][channel]
    max_residual_mv: list[float]
    rms_residual_mv: list[float]
    residual_pass: list[bool]
    up_down_mv: list[list[float]]  # [level][channel], (k - anchor) up minus down
    chip_gain: list[float]
    chip_spread_pct: float
    within_chip_spread_pct: list[float]
    chip_pass: bool  # the roadmap check alone
    stability_names: list[str]  # what DR-17 rule 3 compares: chips (se3) or channels (diff4)
    stability_gain: list[float]
    chip_rule: ChipRule
    passed: bool
    settle_shift_mv: list[float]  # settle take minus fitted take, k - anchor
    holds: list[HoldCheck]
    tone_hz: list[tuple[float, float]]  # candidate frequency, mismatch in Hz
    slow: int
    warnings: list[str]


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
    """Fit every channel onto its anchor and run the checks.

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
    geo = c0_layout.geometry(meas.layout)
    names = geo.layout.names
    means = np.array([t.mean(axis=0) for t in fitted]) * LSB_VOLTS
    gain, offset, residual_all = fit_channels(means[keep], geo)
    residual = residuals(means, gain, offset, geo)
    max_res = np.abs(residual_all).max(axis=0)
    rel = relative(means, geo)
    n = len(plan.levels)
    up_down = rel[:n] - rel[n:][::-1]
    settle_means = np.array([t.mean(axis=0) for t in settle]) * LSB_VOLTS
    settle_rel = relative(settle_means, geo)
    chip, between, within = chip_spreads(gain, geo)
    # Channels outside `gated` (diff4's single-ended refs) are reported, never failed.
    gated = zip(max_res, geo.gated, strict=True)
    residual_pass = [bool(v <= RESIDUAL_LIMIT_MV or not g) for v, g in gated]
    for k in np.flatnonzero(~np.array(geo.gated) & (max_res > UNGATED_FLAG_MV)):
        warnings.append(
            f"{names[k]}: residual {max_res[k]:.2f} mV over {UNGATED_FLAG_MV:g} mV "
            "(reported only; ref level wandered between points)"
        )
    chip_pass = between <= CHIP_GAIN_LIMIT_PCT
    steady = geo.stability(gain, chip)
    rule = chip_rule(chip, reference, pinned, accept_pin_shift, accept_chip_shift, np.array(steady))
    sane = np.array(geo.offset_only) | ((gain >= GAIN_SANITY[0]) & (gain <= GAIN_SANITY[1]))
    for k in np.flatnonzero(~sane):
        warnings.append(f"{names[k]}: gain {gain[k]:.4f}, is it on the harness?")
    hold = plan.hold_take - 1
    holds = [
        hold_check("MEAS", meas.takes[hold], meas.times[hold], geo),
        hold_check("JIG", jig.takes[0], jig.times[0]),
    ]
    observed = [(h.round_ms / 1e3, float(np.median(h.peak_cycles_per_round))) for h in holds]
    slow = meas.slow + jig.slow
    if slow:
        warnings.append(f"slow = {slow}: some conversions timed out or were polled")
    return C0Result(
        run_id=str(meas.meta["run_id"]),
        adc=geo.layout.name,
        channels=list(names),
        sequence=list(plan.sequence),
        ref_volts=[float(v) for v in means[:, geo.anchor[0]]],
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
        stability_names=geo.stability_names,
        stability_gain=steady,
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
        "format": calibration.FORMAT,
        "adc_mode": result.adc,
        "run_id": result.run_id,
        "raw_run": f"data/raw/{result.run_id}",
        "created": created,
        "kiris_git": kiris_git,
        "reference": REFERENCE_TEXT[result.adc],
        "channels": result.channels,
        "gain": result.gain,
        "offset_volts": result.offset_volts,
        "max_residual_mv": result.max_residual_mv,
        "rms_residual_mv": result.rms_residual_mv,
        "chip_gain": result.chip_gain,
        "chip_spread_pct": result.chip_spread_pct,
        "stability_names": result.stability_names,
        "stability_gain": result.stability_gain,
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
            "residual_limit_channels": [
                n
                for n, g in zip(
                    result.channels, c0_layout.GEOMETRIES[result.adc].gated, strict=True
                )
                if g
            ],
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
        load_meas_run(folder, frozenset(c0_layout.GEOMETRIES)),
        load_jig_run(folder),
        Plan.from_json((folder / "plan.json").read_text()),
    )
