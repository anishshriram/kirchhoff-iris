"""What an L1 sweep does: C2 (input inverters, roadmap 6.5) and C4 (ReLU, 6.8, DR-34).

Both sweep inputs over Q3's input range (+-1 V, DAC 1.5-3.5 V), up and then down,
with the other DACs at their rest codes, after a HOLD_ROUNDS hold (DR-30). Each point
is a SETTLE_ROUNDS take (recorded, never fitted) then a ROUNDS take, as for BENCH.

- C2 sweeps x1-x4 in turn and reads up to three x-bar lines on borrowed ADS #3
  channels (y1-y3, the jig unplugged).
- C4 sweeps one input of one hidden neuron (DR-33). Its (-) node is on ADS #4 A2
  (column spare, DR-32) and its op-amp output on a borrowed ADS #3 channel.

Q8 sets the unswept inputs to 2048. Some neurons have no input whose kink lies in
range that way (h3: z = +0.69 V at rest), so `choose` may hold one or more of the
neuron's other inputs at an end of the range. It picks, from the ideal circuit (M1,
code choice only; the analysis uses the measured model), the sweep whose V_lin goes
at least NEED_V past the kink on both sides, holding as few inputs as it can.
"""

import itertools
import json
from dataclasses import dataclass

import numpy as np

from kiris import circuit, protocol
from kiris import positions as pos
from kiris.convert import DAC_STEPS, volts_to_dac_codes
from kiris.network import HIDDEN_NAMES, INPUT_NAMES

EXPERIMENTS = ("C2", "C4")
ADC = "diff4"  # DR-29: the (-) lead needs the spare column
MINUS_COLUMN = "spare"  # DR-32: ADS #4 A2, E e2
OUT_COLUMNS = ("y1", "y2", "y3")  # ADS #3, borrowed while L2 isn't built
DEFAULT_OUT_COLUMN = "y3"
REST_CODE = protocol.DAC_MID
INPUT_V = 1.0  # Q3: inputs span +-1 V
LOW_CODE, HIGH_CODE = (int(c) for c in volts_to_dac_codes([-INPUT_V, INPUT_V]))
COARSE_STEP = 50
FINE_STEP, FINE_HALF = 5, 75  # around the kink, as BENCH (DR-18 knee)
SETTLE_ROUNDS = 5
ROUNDS = 20
HOLD_ROUNDS = 200  # DR-30
NEED_V = 0.3  # V_lin past the kink on each side: the 0.2 V DR-18/DR-20 cut plus points
MAX_NODE_V = 1.5  # Q3: internal nodes within +-1.5 V


class PlanError(ValueError):
    """A plan that breaks Q3 or names something not on L1."""


@dataclass(frozen=True)
class Plan:
    """One L1 sweep; saved as plan.json."""

    experiment: str
    swept: tuple[str, ...]  # inputs swept in turn
    rest: tuple[int, int, int, int]  # x1-x4 codes when not swept
    probes: tuple[tuple[str, str], ...]  # (column, node), as kiris.fake_bench reads them
    neuron: str | None = None  # C4 only
    fine: tuple[int, int, int] | None = None  # C4 only: around the kink
    settle_rounds: int = SETTLE_ROUNDS
    rounds: int = ROUNDS
    hold_rounds: int = HOLD_ROUNDS
    adc: str = ADC

    def __post_init__(self) -> None:
        if self.experiment not in EXPERIMENTS:
            raise PlanError(f"experiment must be one of {EXPERIMENTS}")
        if not self.swept or not set(self.swept) <= set(INPUT_NAMES):
            raise PlanError(f"swept inputs must be from {INPUT_NAMES}")
        if any(not LOW_CODE <= c <= HIGH_CODE for c in self.rest):
            raise PlanError(f"rest codes must stay within {LOW_CODE}-{HIGH_CODE} (Q3)")
        if (self.experiment == "C4") != (self.neuron is not None):
            raise PlanError("C4 sweeps name a neuron; C2 sweeps don't")
        if self.neuron is not None and self.neuron not in HIDDEN_NAMES:
            raise PlanError(f"neuron must be one of {HIDDEN_NAMES}")
        if self.adc != ADC:
            raise PlanError(f"L1 sweeps need the {ADC} layout (DR-29, DR-32)")

    @property
    def probe_map(self) -> dict[str, str]:
        """node -> column."""
        return {node: column for column, node in self.probes}

    @property
    def codes(self) -> tuple[int, ...]:
        """Every swept code once, ascending."""
        found = set(range(LOW_CODE, HIGH_CODE + 1, COARSE_STEP)) | {HIGH_CODE}
        if self.fine is not None:
            found |= set(range(self.fine[0], self.fine[1] + 1, self.fine[2]))
        return tuple(sorted(found))

    @property
    def sequence(self) -> tuple[tuple[str, int], ...]:
        """(input, code) per fitted take: each swept input up, then down."""
        return tuple((name, code) for name in self.swept for code in self.codes + self.codes[::-1])

    def setting(self, name: str, code: int) -> tuple[int, int, int, int]:
        """x1-x4 codes with `name` at `code` and the rest at their rest codes."""
        codes = list(self.rest)
        codes[INPUT_NAMES.index(name)] = code
        return codes[0], codes[1], codes[2], codes[3]

    @staticmethod
    def fitted_take(point: int) -> int:
        """meas.csv take (1-based) of sequence entry `point` (0-based): hold, then pairs."""
        return 3 + 2 * point

    def to_json(self) -> str:
        """plan.json text."""
        doc = {
            "experiment": self.experiment,
            "neuron": self.neuron,
            "swept": list(self.swept),
            "rest": list(self.rest),
            "probes": {column: node for column, node in self.probes},
            "fine": None if self.fine is None else list(self.fine),
            "codes": list(self.codes),
            "settle_rounds": self.settle_rounds,
            "rounds": self.rounds,
            "hold_rounds": self.hold_rounds,
            "adc": self.adc,
            "meas_takes": "the hold; then settle, fit for each (input, code) in sequence",
        }
        return json.dumps(doc, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        """Read plan.json back."""
        doc = json.loads(text)
        fine = doc.get("fine")
        rest = tuple(int(c) for c in doc["rest"])
        if len(rest) != len(INPUT_NAMES):
            raise PlanError("plan.json rest needs x1-x4")
        return cls(
            experiment=str(doc["experiment"]),
            swept=tuple(str(s) for s in doc["swept"]),
            rest=(rest[0], rest[1], rest[2], rest[3]),
            probes=tuple((str(c), str(n)) for c, n in doc["probes"].items()),
            neuron=None if doc.get("neuron") is None else str(doc["neuron"]),
            fine=None if fine is None else (int(fine[0]), int(fine[1]), int(fine[2])),
            settle_rounds=int(doc["settle_rounds"]),
            rounds=int(doc["rounds"]),
            hold_rounds=int(doc["hold_rounds"]),
            adc=str(doc["adc"]),
        )


def c2_plan(xbars: tuple[str, ...]) -> Plan:
    """C2: sweep the inputs of up to three x-bar lines, read on y1-y3 in that order."""
    if not 1 <= len(xbars) <= len(OUT_COLUMNS) or not set(xbars) <= set(pos.L1_INVERTERS):
        raise PlanError(f"C2 reads one to three of {pos.L1_INVERTERS}")
    if len(set(xbars)) != len(xbars):
        raise PlanError("each x-bar line once")
    swept = tuple(x.removesuffix("bar") for x in xbars)
    probes = tuple(zip(OUT_COLUMNS, xbars, strict=False))
    return Plan("C2", swept, (REST_CODE,) * 4, probes)


@dataclass(frozen=True)
class Choice:
    """A C4 sweep from the ideal circuit: input, rest codes and how far it goes past the kink."""

    swept: str
    rest: tuple[int, int, int, int]
    slope: float  # dV_lin / dx (ideal)
    kink_code: int
    on_v: float  # largest V_lin - h_off over the sweep
    off_v: float  # largest h_off - V_lin over the sweep

    @property
    def held(self) -> int:
        """How many inputs sit away from REST_CODE."""
        return sum(c != REST_CODE for c in self.rest)

    @property
    def enough(self) -> bool:
        """At least NEED_V past the kink on both sides."""
        return min(self.on_v, self.off_v) >= NEED_V


def _ideal(
    positions: tuple[pos.Position, ...],
) -> tuple[tuple[pos.Position, ...], circuit.CircuitParams]:
    l1 = pos.on_boards(positions, ("L1",))
    return l1, circuit.ideal_params(l1)


def inputs_of(neuron: str, positions: tuple[pos.Position, ...]) -> tuple[str, ...]:
    """The inputs neuron feeds on, through either row."""
    rows = {p.source.removesuffix("bar") for p in positions if p.opamp == f"L1.{neuron}"}
    return tuple(x for x in INPUT_NAMES if x in rows)


def assess(
    neuron: str, swept: str, rest: tuple[int, int, int, int], positions: tuple[pos.Position, ...]
) -> Choice | None:
    """The sweep's reach past the kink; None if V_lin breaks Q3 or never crosses h_off."""
    l1, params = _ideal(positions)
    v_ref = params.v_ref
    rest_v = np.array(rest) * circuit.V_5V_NOMINAL / DAC_STEPS - v_ref
    grid = np.linspace(-INPUT_V, INPUT_V, 201)
    x = np.tile(rest_v, (len(grid), 1))
    k = INPUT_NAMES.index(swept)
    x[:, k] = grid
    j = HIDDEN_NAMES.index(neuron)
    z = circuit.simulate(l1, params, x).z[:, j]
    h_off = circuit.hidden_off_level(neuron, l1, params)
    slope = float((z[-1] - z[0]) / (grid[-1] - grid[0]))
    top, bottom = float(np.max(z)), float(np.min(z))
    if slope == 0.0 or top > MAX_NODE_V:
        return None
    kink = float(grid[0] + (h_off - z[0]) / slope)
    if not -INPUT_V < kink < INPUT_V:
        return None
    code = int(volts_to_dac_codes([kink])[0])
    return Choice(swept, rest, slope, code, top - h_off, h_off - bottom)


def choose(neuron: str, positions: tuple[pos.Position, ...], swept: str | None = None) -> Choice:
    """The C4 sweep for `neuron`: enough reach, fewest held inputs, then the steepest.

    If no sweep reaches NEED_V on both sides, the one that reaches furthest; the
    analysis then warns where too few points lie past DR-18's and DR-20's cuts.
    """
    used = inputs_of(neuron, positions)
    if swept is not None and swept not in used:
        raise PlanError(f"{neuron} has no weight from {swept}")
    found: list[Choice] = []
    for k in (swept,) if swept else used:
        others = [x for x in used if x != k]
        for levels in itertools.product((REST_CODE, LOW_CODE, HIGH_CODE), repeat=len(others)):
            rest = [REST_CODE] * len(INPUT_NAMES)
            for x, code in zip(others, levels, strict=True):
                rest[INPUT_NAMES.index(x)] = code
            choice = assess(neuron, k, (rest[0], rest[1], rest[2], rest[3]), positions)
            if choice is not None:
                found.append(choice)
    if not found:
        raise PlanError(f"no sweep of {neuron} crosses its kink within +-{INPUT_V} V (Q3)")
    enough = [c for c in found if c.enough]
    if enough:
        return min(enough, key=lambda c: (c.held, -abs(c.slope)))
    return max(found, key=lambda c: min(c.on_v, c.off_v))  # the furthest reach there is


def c4_plan(choice: Choice, neuron: str, out_column: str | None = DEFAULT_OUT_COLUMN) -> Plan:
    """C4 for `neuron` as chosen: (-) on spare (DR-32), the output on `out_column` if read."""
    if out_column is not None and out_column not in OUT_COLUMNS:
        raise PlanError(f"the output lead goes on one of {OUT_COLUMNS}")
    probes = [(MINUS_COLUMN, f"{neuron}.minus")]
    if out_column is not None:
        probes.append((out_column, f"{neuron}.out"))
    lo = max(LOW_CODE, choice.kink_code - FINE_HALF)
    hi = min(HIGH_CODE, choice.kink_code + FINE_HALF)
    return Plan("C4", (choice.swept,), choice.rest, tuple(probes), neuron, (lo, hi, FINE_STEP))
