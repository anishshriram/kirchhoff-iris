"""Reading run folders from `data/raw/` back: metadata, serial log and jig codes.

Read-only (AGENTS.md hard rule 1). A folder is accepted only if its metadata.json
passes `kiris.runs.validate` and its CSV agrees with the serial log line for line,
so an analysis never runs on a damaged or hand-edited run.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt

from kiris import protocol, runs
from kiris.convert import CHANNEL_NAMES

IntArray = npt.NDArray[np.int64]
JIG_HEADER = "take,round,code,top,mid,bot"
MEAS_HEADER = "take,round,set_x1,set_x2,set_x3,set_x4,set_spare," + ",".join(CHANNEL_NAMES)


class RawDataError(ValueError):
    """A run folder is incomplete or inconsistent."""


class IncompleteRunError(RawDataError):
    """A run that stopped early (its notes say so) lacks what an analysis needs."""


@dataclass(frozen=True)
class LogEntry:
    """One serial.log line: when, '>' (PC to Uno) or '<' (Uno to PC), and the text."""

    time: datetime
    direction: str
    text: str


@dataclass(frozen=True)
class MeasRun:
    """MEAS takes: every round's 12 codes (Q10 order), with each take's five DAC codes."""

    folder: Path
    meta: dict[str, object]
    takes: tuple[IntArray, ...]  # each (rounds, 12)
    settings: tuple[tuple[int, ...], ...]  # x1-x4 and spare codes (DR-11 order) per take
    times: tuple[tuple[datetime, ...], ...]
    slow: int


@dataclass(frozen=True)
class JigRun:
    """An E0-style run: every jig round grouped by take, with its time and DAC code."""

    folder: Path
    meta: dict[str, object]
    takes: tuple[IntArray, ...]  # each (rounds, 3): top, mid, bottom codes
    codes: tuple[int, ...]  # spare DAC code (CH 6) per take
    times: tuple[tuple[datetime, ...], ...]  # receive time of each round, per take
    slow: int  # conversions that needed polling, summed over the run (DR-16)


def parse_log(text: str) -> list[LogEntry]:
    """serial.log lines `<ISO time> <direction> <text>` (kiris.instrument.LogLine)."""
    entries: list[LogEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split(" ", 2)
        if len(parts) < 2 or parts[1] not in ("<", ">"):
            raise RawDataError(f"serial.log line {number} is malformed")
        entries.append(LogEntry(datetime.fromisoformat(parts[0]), parts[1], (parts[2:] or [""])[0]))
    return entries


def read_metadata(folder: Path) -> dict[str, object]:
    """metadata.json, checked against the schema."""
    meta = json.loads((folder / "metadata.json").read_text())
    if not isinstance(meta, dict):
        raise RawDataError(f"{folder.name}: metadata.json is not an object")
    errors = runs.validate(meta)
    if errors:
        raise RawDataError(f"{folder.name}: " + "; ".join(errors))
    if meta["run_id"] != folder.name:
        raise RawDataError(f"{folder.name}: run_id {meta['run_id']} does not match the folder")
    return meta


def _parse_csv(
    text: str, name: str, header: str, n_settings: int, n_codes: int
) -> tuple[list[IntArray], list[tuple[int, ...]]]:
    """A run CSV to per-take code arrays and each take's DAC setting."""
    lines = text.splitlines()
    if not lines or lines[0] != header:
        raise RawDataError(f"{name} has the wrong header")
    rows = np.array([[int(v) for v in line.split(",")] for line in lines[1:]], dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 2 + n_settings + n_codes:
        raise RawDataError(f"{name} rows need {2 + n_settings + n_codes} columns")
    takes: list[IntArray] = []
    settings: list[tuple[int, ...]] = []
    for take in range(1, max(rows[:, 0].tolist()) + 1):
        block = rows[rows[:, 0] == take]
        if len(block) == 0 or list(block[:, 1]) != list(range(1, len(block) + 1)):
            raise RawDataError(f"{name} take {take} is missing rounds")
        setting = block[:, 2 : 2 + n_settings]
        if (setting != setting[0]).any():
            raise RawDataError(f"{name} take {take} has more than one DAC setting")
        takes.append(block[:, 2 + n_settings :])
        settings.append(tuple(int(v) for v in setting[0]))
    return takes, settings


def parse_jig_csv(text: str) -> tuple[list[IntArray], list[int]]:
    """jig.csv to per-take code arrays and the CH 6 code of each take."""
    takes, settings = _parse_csv(text, "jig.csv", JIG_HEADER, 1, protocol.N_JIG_CODES)
    return takes, [s[0] for s in settings]


def parse_meas_csv(text: str) -> tuple[list[IntArray], list[tuple[int, ...]]]:
    """meas.csv to per-take (rounds, 12) codes and each take's five DAC codes."""
    n_dacs = len(protocol.DAC_MUX_CHANNELS)
    return _parse_csv(text, "meas.csv", MEAS_HEADER, n_dacs, protocol.N_MEAS_CODES)


def _match_log(
    folder: Path, meta: dict[str, object], takes: list[IntArray], tag: str
) -> tuple[tuple[tuple[datetime, ...], ...], int]:
    """Check every CSV round against the log's D or J lines; return round times and slow."""
    log = parse_log((folder / "serial.log").read_text())
    received = [(e.time, protocol.parse_line(e.text)) for e in log if e.direction == "<"]
    rounds = [(t, r.codes) for t, r in received if isinstance(r, protocol.Round) and r.tag == tag]
    command = "JIG" if tag == "J" else "MEAS"
    ends = [r for _t, r in received if isinstance(r, protocol.End) and r.command == command]
    flat = [tuple(int(v) for v in row) for take in takes for row in take]
    logged = [c for _t, c in rounds]
    # A run stopped early (fault or operator) may log rounds of the interrupted take that
    # never reached the CSV; anything else must match line for line.
    stopped = runs.stopped_early(meta)
    if logged[: len(flat)] != flat or (len(logged) != len(flat) and not stopped):
        raise RawDataError(f"{folder.name}: the CSV does not match the {tag} lines in serial.log")
    times: list[tuple[datetime, ...]] = []
    start = 0
    for take in takes:
        times.append(tuple(t for t, _c in rounds[start : start + len(take)]))
        start += len(take)
    return tuple(times), sum(end.slow for end in ends)


def load_jig_run(folder: Path) -> JigRun:
    """A run's jig.csv, cross-checked: every round must be a `J` line in the log."""
    meta = read_metadata(folder)
    takes, codes = parse_jig_csv((folder / "jig.csv").read_text())
    times, slow = _match_log(folder, meta, takes, "J")
    return JigRun(folder, meta, tuple(takes), tuple(codes), times, slow)


def load_meas_run(folder: Path) -> MeasRun:
    """A run's meas.csv, cross-checked: every round must be a `D` line in the log."""
    meta = read_metadata(folder)
    takes, settings = parse_meas_csv((folder / "meas.csv").read_text())
    times, slow = _match_log(folder, meta, takes, "D")
    return MeasRun(folder, meta, tuple(takes), tuple(settings), times, slow)
