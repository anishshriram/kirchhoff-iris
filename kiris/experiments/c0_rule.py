"""DR-17: the C0 chip-gain check, with ADS #1's stable gain error exempt (roadmap 3.6).

The roadmap check asks the three chips' mean gains (onto ADS #3 A3) to agree within
CHIP_GAIN_LIMIT_PCT. ADS #1 reads 0.32% high, stably (C0 17-38 and 22-25), so DR-17
(owner, 2026-12-11) lets a run pass when only that check fails, provided ADS #2 and #3
still agree within CHIP_GAIN_LIMIT_PCT and every chip's mean gain is within
STABILITY_LIMIT_PCT of the previous complete C0 run (passing or not).
"""

from dataclasses import dataclass

import numpy as np

from kiris.convert import FloatArray

CHIP_GAIN_LIMIT_PCT = 0.15
OTHER_CHIPS = (1, 2)  # ADS #2 and #3 are still held to CHIP_GAIN_LIMIT_PCT; #1 is exempt
STABILITY_LIMIT_PCT = 0.02  # each chip's gain against the previous complete C0 run


@dataclass(frozen=True)
class ChipRule:
    """Which chip check the run met: "roadmap", "DR-17", or None (failed), and why."""

    rule: str | None
    others_spread_pct: float  # ADS #2 against #3
    reference_run: str | None
    change_pct: list[float] | None  # each chip's gain against the reference run
    reason: str


def chip_rule(chip: FloatArray, reference: tuple[str, list[float]] | None) -> ChipRule:
    """The roadmap chip check, else DR-17 against the previous complete C0 run."""
    others = chip[list(OTHER_CHIPS)]
    others_spread = float((np.max(others) - np.min(others)) / np.mean(others) * 100)
    spread = float((np.max(chip) - np.min(chip)) / np.mean(chip) * 100)
    ref_run = reference[0] if reference else None
    change = (
        [float((g - r) / r * 100) for g, r in zip(chip, reference[1], strict=True)]
        if reference
        else None
    )
    if spread <= CHIP_GAIN_LIMIT_PCT:
        return ChipRule("roadmap", others_spread, ref_run, change, "chip spread within the limit")
    if others_spread > CHIP_GAIN_LIMIT_PCT:
        reason = (
            f"ADS #2 and #3 differ by {others_spread:.3f}% (DR-17 limit {CHIP_GAIN_LIMIT_PCT}%)"
        )
        return ChipRule(None, others_spread, ref_run, change, reason)
    if change is None:
        reason = "DR-17 needs a previous complete C0 run; take a second run"
        return ChipRule(None, others_spread, None, None, reason)
    worst = max(abs(c) for c in change)
    if worst > STABILITY_LIMIT_PCT:
        reason = (
            f"a chip gain moved {worst:.3f}% since {ref_run} (DR-17 limit {STABILITY_LIMIT_PCT}%)"
        )
        return ChipRule(None, others_spread, ref_run, change, reason)
    reason = f"ADS #1 exempt; chip gains within {worst:.3f}% of {ref_run}"
    return ChipRule("DR-17", others_spread, ref_run, change, reason)
