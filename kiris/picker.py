"""Resistor picker: nominal parts for every weight and bias position (Q7, roadmap 1.3).

Q7, DR-23: the picker chooses by **nominal** value. A single part if one is within
1% of the target; otherwise the best series or parallel pair if one is within 1%;
otherwise the best of every pair and three-part unit (a + b + c, a || b || c,
(a || b) + c, (a + b) || c). A unit of two or three parts is soldered into one
two-lead part (Q12). Stock is respected. Rounding error is explained, not
avoided: the model uses each part's measured value (Q7), so nothing here needs to
be exact.

Stock (owner, 2026-12-13; `hardware/bom.md`):
- kit: 30 values x 20, 1/4 W 1% (330 ohm, not 300 ohm: roadmap 0.5);
- pack: 10k x 100, 1/2 W 1%. Every 10k in the build comes from the pack, kit 10k
  parts are spares; 3 pack parts sit on BENCH and 25 are reserved for Rf, the
  inverter pairs and the divider (picked by the 10k sort, roadmap 4.3).

Run `python -m kiris.picker` to write `data/build/placement.csv` (kiris.picker_report).
"""

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KIT_OHMS: tuple[float, ...] = (
    10, 22, 47, 100, 150, 200, 220, 270, 330, 470, 510, 680,
    1e3, 2e3, 2.2e3, 3.3e3, 4.7e3, 5.1e3, 6.8e3, 10e3, 20e3, 47e3, 51e3, 68e3,
    100e3, 220e3, 300e3, 470e3, 680e3, 1e6,
)  # fmt: skip
KIT_PER_VALUE = 20
PACK_OHMS = 10e3
PACK_FREE = 97  # 100 less BENCH's Rf and divider pair (owner, 2026-12-13)
PACK_RESERVED = 7 + 2 * 8 + 2  # Rf, 8 inverter pairs (L1 and L2), the L1 divider pair
SINGLE_LIMIT = 0.01  # Q7: a single part within 1%

KIT, PACK = "kit", "pack"


def default_stock() -> dict[float, int]:
    """Parts available to weights and biases, by nominal value (10k: the free pack)."""
    stock = {v: KIT_PER_VALUE for v in KIT_OHMS}
    stock[PACK_OHMS] = PACK_FREE - PACK_RESERVED  # kit 10k parts stay spares
    return stock


def source_of(ohms: float) -> str:
    """Which batch a nominal value comes from."""
    return PACK if ohms == PACK_OHMS else KIT


def name(ohms: float) -> str:
    """Kit-style value name: 330, 2.2k, 47k, 1M."""
    for scale, suffix in ((1e6, "M"), (1e3, "k")):
        if ohms >= scale:
            return f"{ohms / scale:g}{suffix}"
    return f"{ohms:g}"


SINGLE, SERIES, PARALLEL = "single", "series", "parallel"
PAR_THEN_SERIES = "parallel+series"  # (a || b) + c
SERIES_THEN_PAR = "series||parallel"  # (a + b) || c


def _par(*ohms: float) -> float:
    return 1.0 / sum(1.0 / v for v in ohms)


@dataclass(frozen=True)
class Part:
    """One position's part: a single resistor or a soldered unit of two or three (Q12, DR-23).

    For the mixed kinds the first two values form the inner pair and the last is c.
    """

    values: tuple[float, ...]
    kind: str

    @property
    def ohms(self) -> float:
        """Nominal resistance."""
        v = self.values
        if self.kind == PARALLEL:
            return _par(*v)
        if self.kind == PAR_THEN_SERIES:
            return _par(v[0], v[1]) + v[2]
        if self.kind == SERIES_THEN_PAR:
            return _par(v[0] + v[1], v[2])
        return float(sum(v))

    @property
    def label(self) -> str:
        """`47k`, `47k+68k`, `10k||10k`, `(10k+47k)||100k`, ..."""
        n = [name(x) for x in self.values]
        if self.kind == PAR_THEN_SERIES:
            return f"({n[0]}||{n[1]})+{n[2]}"
        if self.kind == SERIES_THEN_PAR:
            return f"({n[0]}+{n[1]})||{n[2]}"
        return ("||" if self.kind == PARALLEL else "+").join(n)

    @property
    def sources(self) -> str:
        """The batch of each value, e.g. `kit+pack`."""
        return "+".join(source_of(v) for v in self.values)


def error(part: Part, target: float) -> float:
    """Relative error of the nominal value against the target."""
    return part.ohms / target - 1


def candidates(values: Iterable[float], triples: bool = True) -> list[Part]:
    """Every single part, pair and (DR-23) three-part unit of the given values."""
    vals = sorted(set(values))
    parts = [Part((v,), SINGLE) for v in vals]
    for a, b in itertools.combinations_with_replacement(vals, 2):
        parts += [Part((a, b), SERIES), Part((a, b), PARALLEL)]
    if triples:
        for a, b, c in itertools.combinations_with_replacement(vals, 3):
            parts += [Part((a, b, c), SERIES), Part((a, b, c), PARALLEL)]
        for a, b in itertools.combinations_with_replacement(vals, 2):
            for c in vals:
                parts += [Part((a, b, c), PAR_THEN_SERIES), Part((a, b, c), SERIES_THEN_PAR)]
    return parts


def _fits(part: Part, stock: Mapping[float, int]) -> bool:
    need: dict[float, int] = {}
    for v in part.values:
        need[v] = need.get(v, 0) + 1
    return all(stock.get(v, 0) >= n for v, n in need.items())


def rank_key(part: Part, target: float) -> tuple[int, float, int, str]:
    """Sort key under Q7 and DR-23: tier first (singles within 1%, then pairs within 1%,
    then everything else), then the smallest error, fewer parts, the label."""
    err = abs(error(part, target))
    n = len(part.values)
    tier = 0 if (n == 1 and err <= SINGLE_LIMIT) else 1 if (n == 2 and err <= SINGLE_LIMIT) else 2
    return tier, err, n, part.label


def ranked(target: float, stock: Mapping[float, int], pool: list[Part]) -> list[Part]:
    """The parts in stock for one target, best first (rank_key)."""
    return sorted((p for p in pool if _fits(p, stock)), key=lambda p: rank_key(p, target))


def pick(target: float, stock: Mapping[float, int], pool: list[Part] | None = None) -> Part:
    """Q7's choice for one target from what is in stock."""
    options = [p for p in (pool if pool is not None else candidates(stock)) if _fits(p, stock)]
    if not options:
        raise ValueError(f"no part in stock for {target:.0f} ohm")
    return min(options, key=lambda p: rank_key(p, target))


def allocate(
    targets: Mapping[str, float], stock: Mapping[float, int] | None = None
) -> dict[str, Part]:
    """A part for every position, taking stock as it goes.

    The positions whose best possible part is furthest off pick first, so stock
    limits fall on the positions with the most good alternatives.
    """
    left = dict(stock if stock is not None else default_stock())
    pool = candidates(left)
    order = sorted(
        targets, key=lambda pid: -abs(error(pick(targets[pid], left, pool), targets[pid]))
    )
    chosen: dict[str, Part] = {}
    for pid in order:
        part = pick(targets[pid], left, pool)
        for v in part.values:
            left[v] -= 1
        chosen[pid] = part
    return {pid: chosen[pid] for pid in targets}


def stock_used(parts: Iterable[Part]) -> dict[str, int]:
    """How many of each value the parts use, by value name."""
    used: dict[float, int] = {}
    for part in parts:
        for v in part.values:
            used[v] = used.get(v, 0) + 1
    return {name(v): n for v, n in sorted(used.items())}


if __name__ == "__main__":
    import sys

    from kiris import picker_report

    sys.exit(picker_report.main())
