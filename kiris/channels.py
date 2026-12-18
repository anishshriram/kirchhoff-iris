"""The two ADC channel layouts: what each code on a `D` line measures, and in which order.

- `se3` (Q10, firmware up to aef6a65): 3 ADS1115, every input single-ended. A `D`
  line has 12 codes, chip-major (ADS #1 A0-A3, #2 A0-A3, #3 A0-A3): x1-x4, h1-h4,
  y1-y3, ref. Wire order and node order are the same.
- `diff4` (DR-29): 4 ADS1115 with ref on A3 of every chip. Slots 0-2 read A0-A3,
  A1-A3, A2-A3 differentially and slot 3 reads A3 single-ended. A `D` line has 16
  codes in wire order: chips 1-4 slots 0-2, then the four refs. Channel map: ADS #1
  x1 x2 x3, #2 h1 h2 h3, #3 y1 y2 y3, #4 x4 h4 spare (DIV for now).

Run files store diff4 codes in node order (x1-x4, h1-h4, y1-y3, spare, ref_1-ref_4).
Reordering is not conversion: the codes stay raw (AGENTS.md hard rule 3).
"""

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from kiris.network import HIDDEN_NAMES, INPUT_NAMES, OUTPUT_NAMES

LayoutName: TypeAlias = Literal["se3", "diff4"]
DEFAULT_LAYOUT: LayoutName = "se3"  # metadata or VER without an adc mode: the old firmware
N_REFS = 4  # DR-29: ref on A3 of each chip
REF_NAMES = tuple(f"ref_{c}" for c in range(1, N_REFS + 1))


@dataclass(frozen=True)
class Layout:
    """One layout: node-order names, and where each node sits on the ADCs and the wire."""

    name: LayoutName
    names: tuple[str, ...]  # node order (run files, analysis)
    chip: tuple[int, ...]  # ADS index 0-3 of each node-order column
    slot: tuple[int, ...]  # conversion slot 0-3 of each node-order column
    wire: tuple[int, ...]  # node-order column of each code on the D line

    @property
    def width(self) -> int:
        """Codes per round."""
        return len(self.names)

    def index(self, name: str) -> int:
        """Node-order column of `name`."""
        return self.names.index(name)


def _se3() -> Layout:
    names = (*INPUT_NAMES, *HIDDEN_NAMES, *OUTPUT_NAMES, "ref")
    n = len(names)
    return Layout(
        "se3",
        names,
        tuple(i // 4 for i in range(n)),
        tuple(i % 4 for i in range(n)),
        tuple(range(n)),
    )


# DR-29 wiring: (chip, slot) of each signal.
_DIFF4_SIGNALS = {
    "x1": (0, 0), "x2": (0, 1), "x3": (0, 2),
    "h1": (1, 0), "h2": (1, 1), "h3": (1, 2),
    "y1": (2, 0), "y2": (2, 1), "y3": (2, 2),
    "x4": (3, 0), "h4": (3, 1), "spare": (3, 2),
}  # fmt: skip


def _diff4() -> Layout:
    names = (*INPUT_NAMES, *HIDDEN_NAMES, *OUTPUT_NAMES, "spare", *REF_NAMES)
    place = {**_DIFF4_SIGNALS, **{r: (c, 3) for c, r in enumerate(REF_NAMES)}}
    chip = tuple(place[n][0] for n in names)
    slot = tuple(place[n][1] for n in names)
    # Wire order: slots 0-2 chip by chip, then the single-ended refs (slot 3) chip by chip.
    order = sorted(range(len(names)), key=lambda i: (slot[i] == 3, chip[i], slot[i]))
    return Layout("diff4", names, chip, slot, tuple(order))


LAYOUTS: dict[LayoutName, Layout] = {"se3": _se3(), "diff4": _diff4()}
SE3 = LAYOUTS["se3"]
DIFF4 = LAYOUTS["diff4"]
WIDTHS = {layout.width: layout for layout in LAYOUTS.values()}


def layout(name: object) -> Layout:
    """The layout called `name`; None (absent) means se3."""
    key = DEFAULT_LAYOUT if name is None else name
    for known, found in LAYOUTS.items():
        if key == known:
            return found
    raise ValueError(f"unknown ADC layout {name!r}; expected one of {sorted(LAYOUTS)}")


def wire_to_node(codes: npt.ArrayLike, which: Layout) -> npt.NDArray[np.int64]:
    """Codes (..., width) as sent on the D line to node order."""
    c = np.asarray(codes, dtype=np.int64)
    if c.shape[-1] != which.width:
        raise ValueError(f"{which.name} rounds have {which.width} codes, got shape {c.shape}")
    out = np.empty_like(c)
    out[..., list(which.wire)] = c
    return out


def node_to_wire(codes: npt.ArrayLike, which: Layout) -> npt.NDArray[np.int64]:
    """Codes (..., width) in node order to the order the D line sends them."""
    c = np.asarray(codes, dtype=np.int64)
    if c.shape[-1] != which.width:
        raise ValueError(f"{which.name} rounds have {which.width} codes, got shape {c.shape}")
    return c[..., list(which.wire)]
