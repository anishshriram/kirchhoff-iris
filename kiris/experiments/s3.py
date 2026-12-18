"""S3: Monte Carlo of the error before calibration, and what calibration leaves (Q14 S3).

Roadmap 1.4: the pre-calibration error per node and the flowers at risk of flipping.
1,000 seeded trials of the built circuit (`kiris.montecarlo`) over all 150 flowers,
read as the instrument reads them, compared with M1 (trained values) and M2 (the picked
parts' nominal values). The same seed is used for every configuration, so a source
switched off changes only its own contribution (every draw is made either way).

Also reported: the error budget per source (each alone), a uniform +-1% tolerance
sensitivity, the range checks (Q3, DR-6, the ADC's 4.096 V), the ADC load on h when
its neuron is off (DR-12) and the residual left once parts, Vos and ref are measured
(Q11, the Q1 5 mV budget). Effects outside the circuit model (finite open-loop gain,
diode leakage; S5) and ADC noise (E2) are not included.
"""

import sys
from dataclasses import dataclass

import numpy as np

from kiris import data, network, paths, placement, weights_file
from kiris import montecarlo as mc
from kiris import positions as pos
from kiris.convert import FloatArray

N_TRIALS = 1000
SEED = 3
MAIN = mc.Spec()
UNIFORM = mc.Spec(tolerance=mc.UNIFORM, tol=0.01)
VOS_SDS = (1e-4, 5e-4, 1e-3)  # V: how well Vos is measured (the quiet-node question)
Q1_LIMIT_MV = 5.0
RANGE_LIMIT = 1.5  # Q3: signal nodes within +-1.5 V of ref
ADC_CEILING = 4.096  # Q3, Q10: GAIN_ONE full scale
OPAMP_RAIL = 0.025  # MCP6002 output within 25 mV of the rail (DR-19)
D2_DROP = 0.7  # DR-6: the hidden op-amp pin sits up to ~0.7 V above h
NODES = (*network.INPUT_NAMES, *network.HIDDEN_NAMES, *network.OUTPUT_NAMES)
Y = slice(8, 11)


@dataclass(frozen=True)
class Flip:
    """One flower's risk of changing class (Q1 criterion 2)."""

    flower: int  # 1-based
    m1_class: int
    m1_margin_mv: float
    m2_margin_mv: float
    p_flip: float
    p_flip_uniform: float


@dataclass(frozen=True)
class Ranges:
    """Range checks over every trial (Q3, DR-6, Q10)."""

    signal_nodes: dict[str, dict[str, float]]  # group -> max_v, p99_v, trials_over
    adc_max_abs_v: float
    adc_trials_over: float
    hidden_pin_min_headroom_v: float


Stats = dict[str, dict[str, float]]  # node -> rms_mv, p95_mv, max_mv


@dataclass(frozen=True)
class Result:
    """Everything S3 reports."""

    trials: int
    seed: int
    spec: dict[str, mc.Spec]
    vs_m1: Stats
    vs_m2: Stats
    uniform_vs_m1: Stats
    budget_vs_m1: dict[str, dict[str, float]]  # source -> node -> RMS mV
    budget_rss: dict[str, float]
    flips: list[Flip]
    ranges: Ranges
    adc_load: dict[str, dict[str, float]]
    calibrated: dict[str, dict[str, float]]  # Vos accuracy -> node -> RMS mV


def setup() -> tuple[mc.Build, FloatArray]:
    """The circuit as placed (placement.csv) and the 150 flowers scaled as in training."""
    model = weights_file.load(paths.WEIGHTS_JSON)
    positions = pos.build(model.network, model.masks)
    rows = placement.read(paths.PLACEMENT_CSV)
    parts = {r.position_id: mc.parse_part(r.parts) for r in rows}
    build = mc.Build(positions, parts, placement.nominal_ohms(rows))
    return build, data.scale(data.load().features, model.scaling)


def node_stats(err: FloatArray) -> Stats:
    """RMS, 95th percentile of |error| and max |error| per node (mV) over trials and flowers."""
    flat = np.abs(err.reshape(-1, err.shape[-1])) * 1e3
    rms = np.sqrt(np.mean(flat**2, axis=0))
    p95 = np.percentile(flat, 95, axis=0)
    worst = flat.max(axis=0)
    return {
        n: {"rms_mv": float(r), "p95_mv": float(p), "max_mv": float(w)}
        for n, r, p, w in zip(NODES, rms, p95, worst, strict=True)
    }


def rms_of(err: FloatArray) -> dict[str, float]:
    """RMS per node (mV)."""
    return {n: s["rms_mv"] for n, s in node_stats(err).items()}


def margins(y: FloatArray) -> FloatArray:
    """Top-two margin per flower (V)."""
    top = np.sort(y, axis=-1)
    result: FloatArray = top[..., -1] - top[..., -2]
    return result


def flips(main: FloatArray, uniform: FloatArray, m1: FloatArray, m2: FloatArray) -> list[Flip]:
    """Every flower: its M1 class and margin, and how often the readings pick another."""
    cls = np.argmax(m1[:, Y], axis=1)
    p_main = np.mean(np.argmax(main[:, :, Y], axis=2) != cls, axis=0)
    p_uni = np.mean(np.argmax(uniform[:, :, Y], axis=2) != cls, axis=0)
    m1_margin, m2_margin = margins(m1[:, Y]), margins(m2[:, Y])
    return [
        Flip(
            i + 1,
            int(cls[i]) + 1,
            float(m1_margin[i]) * 1e3,
            float(m2_margin[i]) * 1e3,
            float(p_main[i]),
            float(p_uni[i]),
        )
        for i in range(len(cls))
    ]


def ranges(truth: list[network.Nodes], trials: list[mc.Trial]) -> Ranges:
    """Range checks on the true nodes of every trial (Q3, DR-6, Q10)."""
    groups: dict[str, dict[str, float]] = {}
    for name in ("xbar", "z", "h", "hbar", "y"):
        peak = np.array([float(np.max(np.abs(getattr(t, name)))) for t in truth])
        groups[name] = {
            "max_v": float(peak.max()),
            "p99_v": float(np.percentile(peak, 99)),
            "trials_over": float(np.mean(peak > RANGE_LIMIT)),
        }
    absolute = np.array(
        [
            tr.params.v_ref + max(float(np.max(np.column_stack([t.x, t.h, t.y]))), 0.0)
            for t, tr in zip(truth, trials, strict=True)
        ]
    )
    headroom = np.array(
        [
            tr.v5 - OPAMP_RAIL - (tr.params.v_ref + float(np.max(t.h)) + D2_DROP)
            for t, tr in zip(truth, trials, strict=True)
        ]
    )
    return Ranges(
        groups,
        float(absolute.max()),
        float(np.mean(absolute > ADC_CEILING)),
        float(headroom.min()),
    )


def adc_load(build: mc.Build) -> dict[str, dict[str, float]]:
    """DR-12: h's resistance when off, and the ADC current that shifts it by 0.1 mV."""
    out = {}
    for name, r_th in mc.thevenin_off(build, build.nominal).items():
        out[name] = {"r_off_ohms": r_th, "mv_per_ua": r_th * 1e-3, "na_for_0p1_mv": 1e5 / r_th}
    return out


def residuals(
    build: mc.Build,
    readings: FloatArray,
    truth: list[network.Nodes],
    trials: list[mc.Trial],
) -> dict[str, dict[str, float]]:
    """RMS of readings minus the calibrated model per node (mV), for each Vos accuracy."""
    out = {}
    for sd in VOS_SDS:
        rng = np.random.default_rng(SEED)
        cal = mc.Calibration(vos_sd=sd)
        pred = np.stack(
            [
                mc.calibrated(build, tr, t.x, cal, MAIN.adc_lsb, rng)
                for t, tr in zip(truth, trials, strict=True)
            ]
        )
        out[f"{sd * 1e3:g} mV"] = rms_of(readings - pred)
    return out


def analyse(build: mc.Build, x: FloatArray, n: int = N_TRIALS) -> Result:
    """Everything S3 reports, as plain data."""
    m1, m2 = mc.model(build, "M1", x), mc.model(build, "M2", x)
    main, truth, trials = mc.run_trials(build, MAIN, mc.SOURCES, x, n, SEED)
    uniform, _, _ = mc.run_trials(build, UNIFORM, mc.SOURCES, x, n, SEED)
    budget = {}
    for source in mc.SOURCES:
        alone, _, _ = mc.run_trials(build, MAIN, (source,), x, n, SEED)
        budget[source] = rms_of(alone - m1)
    rss = {k: float(np.sqrt(sum(b[k] ** 2 for b in budget.values()))) for k in NODES}
    return Result(
        trials=n,
        seed=SEED,
        spec={"main": MAIN, "uniform": UNIFORM},
        vs_m1=node_stats(main - m1),
        vs_m2=node_stats(main - m2),
        uniform_vs_m1=node_stats(uniform - m1),
        budget_vs_m1=budget,
        budget_rss=rss,
        flips=flips(main, uniform, m1, m2),
        ranges=ranges(truth, trials),
        adc_load=adc_load(build),
        calibrated=residuals(build, main, truth, trials),
    )


def main() -> int:
    """Run S3 and write results/S3."""
    from kiris.experiments import s3_report  # imports this module

    build, x = setup()
    result = analyse(build, x)
    s3_report.write(result)
    print(s3_report.text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
