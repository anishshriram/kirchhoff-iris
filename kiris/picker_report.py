"""`python -m kiris.picker`: pick parts, write placement.csv, and check rounding at M2.

The rounding check runs the circuit model (Q6, DR-12) with every resistor at its
nominal value and no offsets (model level M2, Q14) on all 150 flowers, against the
trained network (M1). Q4: quantization-aware fine-tuning comes in only if rounding
flips a class or noticeably shrinks margins, so a flipped class stops the picker:
it writes the results but not placement.csv, and the owner decides.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from kiris import circuit, data, network, paths, picker, placement, weights_file
from kiris import positions as pos
from kiris.network import NODE_LIMIT, FloatArray, IntArray

RESULTS_PLACEMENT = paths.RESULTS_DIR / "placement"


@dataclass(frozen=True)
class RoundingCheck:
    """M2 against M1 over the flowers."""

    rms_mv: dict[str, float]  # per hidden and output node
    max_mv: dict[str, float]
    flips: list[int]  # flower indices whose class changes
    accuracy_m1: float
    accuracy_m2: float
    min_margin_m1_mv: float
    min_margin_m2_mv: float
    largest_margin_loss_mv: float
    worst_node_m2: float  # largest |node| at M2 (Q3: 1.5)


def margins(y: FloatArray) -> FloatArray:
    """Top output minus the runner-up, per flower (Q1)."""
    top2 = np.sort(y, axis=1)[:, -2:]
    result: FloatArray = top2[:, 1] - top2[:, 0]
    return result


def rounding_check(
    model: weights_file.ModelFile, ohms: dict[str, float], x: FloatArray, labels: IntArray
) -> RoundingCheck:
    """M2 (the given resistances, no offsets, nominal ref and 5V) against M1."""
    positions = pos.build(model.network, model.masks)
    m1 = network.forward(model.network, x)
    m2 = circuit.simulate(
        positions, circuit.CircuitParams(ohms=ohms, vos=dict.fromkeys(pos.OPAMPS, 0.0)), x
    )
    names = (*network.HIDDEN_NAMES, *network.OUTPUT_NAMES)
    diff = np.hstack([m2.h - m1.h, m2.y - m1.y]) * 1e3
    loss = margins(m1.y) - margins(m2.y)
    nodes = np.hstack([m2.xbar, m2.z, m2.h, m2.hbar, m2.y])
    return RoundingCheck(
        rms_mv={n: float(np.sqrt(np.mean(diff[:, k] ** 2))) for k, n in enumerate(names)},
        max_mv={n: float(np.max(np.abs(diff[:, k]))) for k, n in enumerate(names)},
        flips=[int(i) for i in np.flatnonzero(network.predict(m1.y) != network.predict(m2.y))],
        accuracy_m1=float(np.mean(network.predict(m1.y) == labels)),
        accuracy_m2=float(np.mean(network.predict(m2.y) == labels)),
        min_margin_m1_mv=float(np.min(margins(m1.y)) * 1e3),
        min_margin_m2_mv=float(np.min(margins(m2.y)) * 1e3),
        largest_margin_loss_mv=float(np.max(loss) * 1e3),
        worst_node_m2=float(np.max(np.abs(nodes))),
    )


def report(rows: list[placement.Row], picked: dict[str, picker.Part], check: RoundingCheck) -> str:
    """The console report."""
    lines = ["picker: weights and biases (Q7, DR-23: single, pair, or three-part unit)"]
    errors = []
    for r in rows:
        if r.position_id in picked:
            errors.append(abs(float(r.nominal_error_pct)))
            lines.append(
                f"  {r.position_id:<15} {float(r.target_ohms):>9.0f}  {r.parts:<18} "
                f"{r.source:<14} {r.nominal_error_pct:>8}%"
            )
    sizes = [len(p.values) for p in picked.values()]
    lines.append(
        f"  {len(picked)} positions: {sizes.count(1)} single, {sizes.count(2)} pairs, "
        f"{sizes.count(3)} three-part (DR-23); "
        f"error median {np.median(errors):.3f}%, max {max(errors):.3f}%"
    )
    lines.append(f"  stock used: {picker.stock_used(picked.values())}")
    lines.append("M2 (nominal parts, no offsets) against M1 (trained network), 150 flowers:")
    lines.append("  rms mV: " + " ".join(f"{n} {v:.1f}" for n, v in check.rms_mv.items()))
    lines.append("  max mV: " + " ".join(f"{n} {v:.1f}" for n, v in check.max_mv.items()))
    lines.append(
        f"  accuracy M1 {check.accuracy_m1:.3f}, M2 {check.accuracy_m2:.3f}; "
        f"flipped flowers: {check.flips or 'none'}"
    )
    lines.append(
        f"  smallest margin M1 {check.min_margin_m1_mv:.1f} mV, "
        f"M2 {check.min_margin_m2_mv:.1f} mV; "
        f"largest margin loss {check.largest_margin_loss_mv:.1f} mV"
    )
    lines.append(f"  largest |node| at M2 {check.worst_node_m2:.4f} V (Q3 limit {NODE_LIMIT})")
    if check.worst_node_m2 > NODE_LIMIT:
        lines.append(
            "  warning: nominal parts take a node past the Q3 limit; reported, not a stop "
            "(measured parts and offsets move it; S3 judges)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Pick, check at M2, write results; write placement.csv unless rounding flips a class."""
    parser = argparse.ArgumentParser(description="resistor picker (roadmap 1.3)")
    parser.add_argument("--placement", type=Path, default=paths.PLACEMENT_CSV)
    parser.add_argument("--results", type=Path, default=RESULTS_PLACEMENT)
    args = parser.parse_args(argv)

    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    targets = {p.id: p.ideal_ohms for p in positions if p.role in (pos.Role.WEIGHT, pos.Role.BIAS)}
    picked = picker.allocate(targets)
    rows = placement.rows_for(positions, picked)
    iris = data.load()
    x = data.scale(iris.features, model.scaling)
    check = rounding_check(model, placement.nominal_ohms(rows), x, iris.labels)
    print(report(rows, picked, check))

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {
        "stock_used": picker.stock_used(picked.values()),
        "positions": [asdict(r) for r in rows],
        "m2_vs_m1": asdict(check),
    }
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if check.flips:
        print("picker: rounding flips a class; placement.csv not written (Q4: stop and ask)")
        return 1
    try:
        placement.write(rows, args.placement)
    except placement.PlacementError as err:
        print(f"picker: {err}", file=sys.stderr)
        return 1
    print(f"picker: wrote {args.placement} and {args.results / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
