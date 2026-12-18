"""DR-17: the C0 chip-gain check, with ADS #1's stable gain error exempt (roadmap 3.6).

The roadmap check asks the three chips' mean gains (onto ADS #3 A3) to agree within
CHIP_GAIN_LIMIT_PCT. ADS #1 reads 0.32% high, stably (C0 17-38 and 22-25), so DR-17
(owner, 2026-12-11) lets a run pass when only that check fails, provided ADS #2 and #3
still agree within CHIP_GAIN_LIMIT_PCT and every chip's mean gain is within
STABILITY_LIMIT_PCT of the previous complete C0 run (passing or not).
DR-17 amendment (owner, 2026-12-17): every chip's mean gain must also be within
STABILITY_LIMIT_PCT of the pinned C0 file (DR-20), so run-to-run steps can't add up
unnoticed. Fake runs have no pin to compare with (the pin describes the real bench).
Only the owner's `c0 fit --accept-pin-shift` lets a run whose sole failure is the pin
through, so a shift (DR-24's rewire) can be calibrated and then re-pinned.
DR-17 second amendment (owner, 2026-12-17): the owner's `c0 fit --accept-chip-shift
REASON` lets through a run whose sole failure is the gain stability against the
previous run and the pin, for a known step such as DR-27 removing the A0 dip. The
reason is recorded in the calibration file.
DR-29 (four chips, differential): the exemption carries over with ADS #2-#4 held to
CHIP_GAIN_LIMIT_PCT, and rule 3 compares every differential channel's gain instead of
the chip means (`stability`; kiris.experiments.c0_layout). Whether ADS #1 still needs
the exemption is for the first differential C0 to show.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from kiris.convert import FloatArray

CHIP_GAIN_LIMIT_PCT = 0.15
STABILITY_LIMIT_PCT = 0.02  # each chip's gain against the previous run and the pinned file


@dataclass(frozen=True)
class ChipRule:
    """Which chip check the run met: "roadmap", "DR-17", or None (failed), and why."""

    rule: str | None
    others_spread_pct: float  # every chip but ADS #1 (exempt), against each other
    reference_run: str | None
    change_pct: list[float] | None  # each chip's (or channel's) gain against the reference run
    reason: str
    pinned_run: str | None = None
    pinned_change_pct: list[float] | None = None  # the same, against the pinned file
    pin_shift_accepted: bool = False  # owner's --accept-pin-shift let a pin failure through
    chip_shift_accepted: str | None = None  # owner's --accept-chip-shift reason, if used


def _others(n_chips: int) -> str:
    names = [f"#{i}" for i in range(2, n_chips + 1)]
    return "ADS " + ", ".join(names[:-1]) + " and " + names[-1]


def _change_pct(chip: FloatArray, reference: list[float]) -> list[float]:
    return [float((g - r) / r * 100) for g, r in zip(chip, reference, strict=True)]


def chip_rule(
    chip: FloatArray,
    reference: tuple[str, list[float]] | None,
    pinned: tuple[str, list[float]] | None = None,
    accept_pin_shift: bool = False,
    accept_chip_shift: str | None = None,
    stability: FloatArray | None = None,
) -> ChipRule:
    """The roadmap chip check, else DR-17 against the previous complete C0 run.

    `pinned` is the pinned C0 file's name and chip gains (DR-17 amendment); None for
    fake runs, which skips that comparison. `accept_pin_shift` (owner only, `c0 fit`)
    passes a run whose only failure is the pin, and records that it did.
    `accept_chip_shift` (owner only) is a reason that passes a run whose only failure
    is gain stability, against the previous run or the pin, and is recorded.
    `stability` are the values rule 3 compares (default: the chip means); `reference`
    and `pinned` carry the same values from their runs.
    """
    others = chip[1:]  # ADS #1 is exempt (DR-17); the rest must agree
    others_spread = float((np.max(others) - np.min(others)) / np.mean(others) * 100)
    spread = float((np.max(chip) - np.min(chip)) / np.mean(chip) * 100)
    steady = chip if stability is None else stability
    ref_run = reference[0] if reference else None
    change = _change_pct(steady, reference[1]) if reference else None
    pin_run = pinned[0] if pinned else None
    pin_change = _change_pct(steady, pinned[1]) if pinned else None

    def rule(name: str | None, reason: str) -> ChipRule:
        return ChipRule(name, others_spread, ref_run, change, reason, pin_run, pin_change)

    if spread <= CHIP_GAIN_LIMIT_PCT:
        return rule("roadmap", "chip spread within the limit")
    if others_spread > CHIP_GAIN_LIMIT_PCT:
        return rule(
            None,
            f"{_others(len(chip))} differ by {others_spread:.3f}% "
            f"(DR-17 limit {CHIP_GAIN_LIMIT_PCT}%)",
        )
    if change is None:
        return rule(None, "DR-17 needs a previous complete C0 run; take a second run")
    worst = max(abs(c) for c in change)
    pin_worst_all = max(abs(c) for c in pin_change) if pin_change is not None else 0.0
    if accept_chip_shift is not None and max(worst, pin_worst_all) > STABILITY_LIMIT_PCT:
        if not accept_chip_shift.strip():
            raise ValueError("--accept-chip-shift needs a reason")
        pinned_text = f", {pin_worst_all:.3f}% from the pinned {pin_run}" if pin_run else ""
        return dataclasses.replace(
            rule(
                "DR-17",
                f"ADS #1 exempt; chip gains moved {worst:.3f}% since {ref_run}{pinned_text}, "
                f"accepted by the owner (--accept-chip-shift: {accept_chip_shift.strip()})",
            ),
            chip_shift_accepted=accept_chip_shift.strip(),
        )
    if worst > STABILITY_LIMIT_PCT:
        return rule(
            None,
            f"a chip gain moved {worst:.3f}% since {ref_run} (DR-17 limit {STABILITY_LIMIT_PCT}%)",
        )
    if pin_change is not None:
        pin_worst = max(abs(c) for c in pin_change)
        if pin_worst > STABILITY_LIMIT_PCT and accept_pin_shift:
            return dataclasses.replace(
                rule(
                    "DR-17",
                    f"ADS #1 exempt; chip gains within {worst:.3f}% of {ref_run}; "
                    f"{pin_worst:.3f}% from the pinned {pin_run}, accepted by the owner "
                    "(--accept-pin-shift)",
                ),
                pin_shift_accepted=True,
            )
        if pin_worst > STABILITY_LIMIT_PCT:
            return rule(
                None,
                f"a chip gain is {pin_worst:.3f}% from the pinned {pin_run} "
                f"(DR-17 limit {STABILITY_LIMIT_PCT}%)",
            )
        return rule(
            "DR-17",
            f"ADS #1 exempt; chip gains within {worst:.3f}% of {ref_run} "
            f"and {pin_worst:.3f}% of the pinned {pin_run}",
        )
    return rule("DR-17", f"ADS #1 exempt; chip gains within {worst:.3f}% of {ref_run}")
