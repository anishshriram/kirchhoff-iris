"""The hold before a precision MEAS run: is node - ref steady enough (DR-30)?

Every DAC sits at rest for `HOLD_ROUNDS` rounds. For each wired node (BENCH: h, the
op-amp output and x1-x3; L1: h1-h4, plus y1-y3 with L2; unused channels float and are
skipped), the node - ref values are smoothed with a `WINDOW_ROUNDS` moving mean, and
the peak to peak of those means must stay under `LIMIT_MV`. In C1 a failed hold blocks
the Vos takes, because Vos is the number every BENCH prediction carries times the noise
gain; elsewhere it only warns.

The judgement uses raw codes (no C0): it is the spread of a difference, so C0's
offsets cancel, and its gains (within 0.3%) change a 0.5 mV spread by under 2 uV.
The absolute ref level is not judged: since DR-29 every signal is read against ref.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kiris import channels, protocol
from kiris.convert import FloatArray, node_minus_ref

HOLD_ROUNDS = 200
WINDOW_ROUNDS = 20
LIMIT_MV = 0.5
REST_CODES = (protocol.DAC_MID,) * 4  # x1-x4 at rest (Q8)
BLOCKING_EXPERIMENTS = frozenset({"C1"})  # DR-30: the hold gates Vos
# Columns wired on the bench in each layout (kiris.experiments.bench.NODE_COLUMNS):
# x1-x3, h, and the op-amp output (se3: ADS #2 A3 = h4; diff4: ADS #2 A1 = h2).
WIRED_NODES: dict[channels.LayoutName, tuple[str, ...]] = {
    "se3": ("x1", "x2", "x3", "h1", "h4"),
    "diff4": ("x1", "x2", "x3", "h1", "h2"),
}
# The network boards' own nodes (DR-29 map): h1-h4 on ADS #2 A0-A2 and ADS #4 A1 for L1,
# y1-y3 on ADS #3 A0-A2 for L2. Their C1 runs before the inverters, so x1-x3 float.
L1_NODES = ("h1", "h2", "h3", "h4")
L2_NODES = ("y1", "y2", "y3")


def wired_nodes(layout: channels.Layout, boards: Sequence[str]) -> tuple[str, ...]:
    """The nodes the hold judges: the network boards' nodes, else the BENCH map's."""
    if "L1" in boards:
        return L1_NODES + (L2_NODES if "L2" in boards else ())
    return WIRED_NODES[layout.name]


@dataclass(frozen=True)
class HoldResult:
    """Each wired node's smoothed peak to peak (mV) and the verdict."""

    rounds: int
    pp_mv: dict[str, float]
    blocking: bool
    window: int = WINDOW_ROUNDS
    limit_mv: float = LIMIT_MV

    @property
    def failing(self) -> list[str]:
        """The nodes over the limit, in wiring order."""
        return [n for n, pp in self.pp_mv.items() if pp >= self.limit_mv]

    @property
    def ok(self) -> bool:
        """True when every wired node stayed under the limit."""
        return not self.failing

    def summary(self) -> str:
        """One line for the operator: every node's spread, then the verdict."""
        spreads = " ".join(f"{n} {pp:.3f}" for n, pp in self.pp_mv.items())
        head = f"hold {self.rounds} rounds, {self.window}-round means p-p mV: {spreads}"
        if self.ok:
            return f"{head}; ok (< {self.limit_mv} mV, DR-30)"
        action = "blocks this run" if self.blocking else "warning only"
        return f"{head}; over {self.limit_mv} mV: {', '.join(self.failing)} ({action}, DR-30)"

    def as_metadata(self, take: int) -> dict[str, object]:
        """The `hold` entry of metadata.json; `take` is the meas.csv take that holds it."""
        return {
            "take": take,
            "rounds": self.rounds,
            "window": self.window,
            "limit_mv": self.limit_mv,
            "pp_mv": {n: round(pp, 4) for n, pp in self.pp_mv.items()},
            "ok": self.ok,
            "blocking": self.blocking,
        }


def moving_pp(values: npt.ArrayLike, window: int = WINDOW_ROUNDS) -> float:
    """Peak to peak of the `window`-sample moving means of `values` (same unit)."""
    v = np.asarray(values, dtype=np.float64)
    if window < 1 or len(v) < window:
        raise ValueError(f"need at least {window} values for a {window}-sample moving mean")
    means: FloatArray = np.convolve(v, np.ones(window) / window, mode="valid")
    return float(np.ptp(means))


def judge(
    codes: npt.ArrayLike,
    layout: channels.Layout,
    *,
    blocking: bool,
    nodes: Sequence[str] | None = None,
    window: int = WINDOW_ROUNDS,
    limit_mv: float = LIMIT_MV,
) -> HoldResult:
    """DR-30 verdict for hold rounds `codes` (rounds, width) in `layout`'s node order."""
    rows = np.asarray(codes, dtype=np.float64)
    rel: Mapping[str, FloatArray] = node_minus_ref(rows, layout)
    names = WIRED_NODES[layout.name] if nodes is None else tuple(nodes)  # BENCH by default
    pp = {n: moving_pp(rel[n], window) * 1e3 for n in names}
    return HoldResult(len(rows), pp, blocking, window, limit_mv)


def is_blocking(experiment: str) -> bool:
    """Whether a failed hold stops this experiment's takes (DR-30: C1 only)."""
    return experiment in BLOCKING_EXPERIMENTS
