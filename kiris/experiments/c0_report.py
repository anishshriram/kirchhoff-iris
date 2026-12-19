"""C0 outputs: results/C0/<run_id>/ (summary, figure), the console report, and `c0 fit`.

The DR-17 chip rule compares each run with the previous complete C0 run of the same
ADC layout in the same folder (`reference_for`), and with the pin in force before it
when that pin is of the same layout (`pinned_for`; DR-29: a 3-chip pin can't judge a
4-chip run). `make results` regenerates results/C0 from the raw run and
checks that an existing calibration file still matches a fresh fit; it never writes or
rewrites one.
`python -m kiris.experiments.c0 fit RUN` writes data/calibration/C0/<run_id>.json
once, only for a real run that passed (owner, 2026-12-11).
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiris import calibration, channels, paths, runs
from kiris.clock import local_now
from kiris.experiments.c0_analysis import (
    RESIDUAL_LIMIT_MV,
    C0Result,
    analyse,
    calibration_doc,
    load,
)
from kiris.experiments.c0_rule import CHIP_GAIN_LIMIT_PCT
from kiris.rawdata import RawDataError, read_metadata, run_layout

RESULTS_C0 = paths.RESULTS_DIR / "C0"
MATCH_TOLERANCE = 1e-9


def plot(result: C0Result, path: Path) -> None:
    """Residual per channel against the anchor's volts, and the gains by chip."""
    fig, (res_ax, gain_ax) = plt.subplots(2, 1, figsize=(8, 7))
    ref = np.array(result.ref_volts)
    residual = np.array(result.residual_mv)
    n = len(ref) // 2
    names = result.channels
    for k, name in enumerate(names):
        color = f"C{k % 10}"
        res_ax.plot(ref[:n], residual[:n, k], ".-", color=color, linewidth=0.6, label=name)
        res_ax.plot(ref[n:], residual[n:, k], "x--", color=color, linewidth=0.4, markersize=3)
    for limit in (RESIDUAL_LIMIT_MV, -RESIDUAL_LIMIT_MV):
        res_ax.axhline(limit, color="red", linewidth=0.6, linestyle=":")
    anchor = "A3 (ref)" if result.adc == "se3" else "ADS #3 A0-A3 (y1 - ref)"
    res_ax.set_xlabel(f"{anchor} reading (V)")
    res_ax.set_ylabel("residual (mV)")
    res_ax.set_title(f"C0 {result.run_id}: residual from each channel's line (. up, x down)")
    res_ax.legend(fontsize=7, ncol=6)
    gain_pct = (np.array(result.gain) - 1) * 100
    chip_of = channels.layout(result.adc).chip
    gain_ax.bar(range(len(gain_pct)), gain_pct, color=[f"C{chip_of[k]}" for k in range(len(names))])
    gain_ax.set_xticks(range(len(names)), names, fontsize=7)
    gain_ax.set_ylabel("gain onto the anchor minus 1 (%)")
    gain_ax.set_title(
        f"chip spread {result.chip_spread_pct:.3f}% (limit {CHIP_GAIN_LIMIT_PCT}%)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(result: C0Result, out: Path = RESULTS_C0) -> Path:
    """summary.json and c0.png, regenerated from the raw run (Q15)."""
    folder = out / result.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    plot(result, folder / "c0.png")
    return folder


def report(result: C0Result) -> str:
    """The console summary."""
    verdict = (
        f"meets the checks (chip rule: {result.chip_rule.rule})"
        if result.passed
        else "does NOT meet the checks"
    )
    lines = [f"C0 {result.run_id} ({result.adc}): {verdict} (gated by the owner and the Reviewer)"]
    for k, name in enumerate(result.channels):
        over = result.max_residual_mv[k] > RESIDUAL_LIMIT_MV
        mark = "OVER" if not result.residual_pass[k] else ("over, reported only" if over else "ok")
        up_down = max(abs(row[k]) for row in result.up_down_mv)
        lines.append(
            f"  {name:>4}: gain {result.gain[k]:.5f}, "
            f"offset {result.offset_volts[k] * 1e3:+.3f} mV, "
            f"residual max {result.max_residual_mv[k]:.3f} mV ({mark}) rms "
            f"{result.rms_residual_mv[k]:.3f}, up-down max {up_down:.3f} mV, "
            f"settle shift {result.settle_shift_mv[k]:+.3f} mV"
        )
    chips = ", ".join(f"#{i + 1} {g:.5f}" for i, g in enumerate(result.chip_gain))
    within = ", ".join(f"{w:.3f}%" for w in result.within_chip_spread_pct)
    lines.append(
        f"  chip gains {chips}: spread {result.chip_spread_pct:.3f}% "
        f"(limit {CHIP_GAIN_LIMIT_PCT}%, {'ok' if result.chip_pass else 'OVER'}); within {within}"
    )
    for h in result.holds:
        sd = " ".join(f"{v:.2f}" for v in h.sd_mv)
        peaks = float(np.median(h.peak_cycles_per_round))
        lines.append(
            f"  {h.kind} hold, {h.round_ms:.2f} ms per round: sd mV {sd}; peak {peaks:.3f} c/round"
        )
        if h.sd_vs_ref_mv is not None:
            vs = " ".join(f"{v:.2f}" for v in h.sd_vs_ref_mv)
            lines.append(f"    minus A3 in the same round, sd mV {vs}")
    tones = ", ".join(f"{f:.2f} Hz (off by {m:.3f})" for f, m in result.tone_hz)
    lines.append(f"  tone fitting both holds: {tones}")
    rule = result.chip_rule
    lines.append(f"  chip rule: {rule.rule or 'FAILED'}: {rule.reason}")
    what = "chip gains" if result.adc == "se3" else "channel gains"
    labels = [n.replace("ADS ", "") for n in result.stability_names]
    if rule.change_pct is not None:
        changes = ", ".join(f"{n} {c:+.3f}%" for n, c in zip(labels, rule.change_pct, strict=True))
        lines.append(f"    {what} against {rule.reference_run}: {changes}")
    if rule.pinned_change_pct is not None:
        pairs = zip(labels, rule.pinned_change_pct, strict=True)
        changes = ", ".join(f"{n} {c:+.3f}%" for n, c in pairs)
        lines.append(f"    {what} against the pinned {rule.pinned_run}: {changes}")
    lines.extend(f"  warning: {w}" for w in result.warnings)
    return "\n".join(lines)


def check_calibration(result: C0Result, directory: Path = calibration.C0_DIR) -> str | None:
    """A note if this run has a calibration file that no longer matches a fresh fit."""
    path = directory / f"{result.run_id}.json"
    if not path.is_file():
        return None
    doc = calibration.read(path)
    stored = np.array([doc["gain"], doc["offset_volts"]], dtype=np.float64)
    fresh = np.array([result.gain, result.offset_volts])
    if np.allclose(stored, fresh, rtol=0, atol=MATCH_TOLERANCE):
        return f"  calibration file {path.name} matches this fit"
    return f"  warning: {path.name} differs from a fresh fit (the file is kept; owner decides)"


def reference_for(folder: Path) -> tuple[str, list[float]] | None:
    """DR-17: the newest complete C0 run before this one in the same folder (fake with
    fake, and of the same ADC layout, DR-29), with the gains rule 3 compares."""
    meta = read_metadata(folder)
    fake = bool(meta.get("fake"))
    layout = run_layout(meta)
    here = calibration.run_order(folder)
    earlier = []
    for path in folder.parent.glob("C0_*"):
        try:
            if (path / "metadata.json").is_file() and calibration.run_order(path) < here:
                earlier.append(path)
        except calibration.CalibrationError:
            continue  # not a run folder name
    for candidate in sorted(earlier, key=calibration.run_order, reverse=True):
        try:
            other = read_metadata(candidate)
            if bool(other.get("fake")) != fake or run_layout(other) is not layout:
                continue
            return candidate.name, analyse(*load(candidate)).stability_gain
        except (RawDataError, ValueError, OSError):
            continue  # stopped or unreadable: not a complete run
    return None


def pinned_for(folder: Path) -> tuple[str, list[float]] | None:
    """DR-17 amendment, DR-26: the C0 file pinned before this run, and its rule-3 gains.

    None for a fake run (the pin describes the real bench), for a run older than
    every pin, and for a pin of another ADC layout (DR-29: the first diff4 C0 has no
    diff4 pin to hold to; DR-17 then relies on the previous diff4 run).
    """
    from kiris.experiments.bench_model import pin_for_run  # avoids an import cycle

    meta = read_metadata(folder)
    if meta.get("fake"):
        return None
    path = pin_for_run(folder.name, before=True)
    if path is None:
        return None
    doc = calibration.read(path)
    if calibration.layout_of(doc) is not run_layout(meta):
        return None
    gains = doc.get("stability_gain", doc["chip_gain"])
    if not isinstance(gains, list):
        raise calibration.CalibrationError(f"{path.name}: stability gains are not a list")
    return path.stem, [float(g) for g in gains]


def accepted_shift(folder: Path, directory: Path = calibration.C0_DIR) -> bool:
    """Whether the owner's `c0 fit --accept-pin-shift` is recorded in this run's own file."""
    path = directory / f"{folder.name}.json"
    return path.is_file() and calibration.read(path).get("pin_shift_accepted") is True


def accepted_chip_shift(folder: Path, directory: Path = calibration.C0_DIR) -> str | None:
    """The reason the owner gave with `c0 fit --accept-chip-shift`, if this run's file has one."""
    path = directory / f"{folder.name}.json"
    reason = calibration.read(path).get("chip_shift_accepted") if path.is_file() else None
    return reason if isinstance(reason, str) and reason.strip() else None


def analyse_folder(
    folder: Path, accept_pin_shift: bool = False, accept_chip_shift: str | None = None
) -> C0Result:
    """One C0 run folder with both DR-17 references: its predecessor and the pin.

    Results honour an acceptance already recorded by `c0 fit`; they never grant one.
    """
    return analyse(
        *load(folder),
        reference=reference_for(folder),
        pinned=pinned_for(folder),
        accept_pin_shift=accept_pin_shift or accepted_shift(folder),
        accept_chip_shift=accept_chip_shift or accepted_chip_shift(folder),
    )


def run(folder: Path, out: Path = RESULTS_C0) -> C0Result:
    """Analyse one C0 run folder (DR-17 against its predecessor and the pin); write results."""
    result = analyse_folder(folder)
    write_results(result, out)
    return result


def fit_command(
    folder: Path,
    directory: Path | None = None,
    accept_pin_shift: bool = False,
    accept_chip_shift: str | None = None,
) -> int:
    """`c0 fit`: write the calibration file for a real, passing run; never overwrite.

    `accept_pin_shift` (owner only, DR-17 amendment) lets through a run whose only
    failure is its distance from the pinned file; the file records that it did.
    `accept_chip_shift` (owner only, DR-17 second amendment) is a reason that lets
    through a run whose only failure is gain stability; the file records the reason.
    Re-pinning bench.json stays a separate, deliberate change (DR-20).
    """
    meta = read_metadata(folder)
    if meta.get("fake"):
        print(f"c0: {folder.name} is fake data; no calibration written", file=sys.stderr)
        return 1
    if accept_chip_shift is not None and not accept_chip_shift.strip():
        print("c0: --accept-chip-shift needs a reason", file=sys.stderr)
        return 1
    result = analyse_folder(folder, accept_pin_shift, accept_chip_shift)
    print(report(result))
    if not result.passed:
        print("c0: the run does not meet the checks; no calibration written", file=sys.stderr)
        return 1
    doc = calibration_doc(result, runs.kiris_git(), local_now().isoformat(timespec="seconds"))
    try:
        path = calibration.save(doc, directory or calibration.C0_DIR)
    except calibration.CalibrationError as err:
        print(f"c0: {err}", file=sys.stderr)
        return 1
    print(f"c0: wrote {path}")
    return 0
