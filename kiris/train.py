"""Constrained training of the 4 -> 4 -> 3 ReLU network (stage S1).

Implements decision Q4 with the Q3 signal scale:
- PyTorch on the CPU in float64, fixed seed, full-batch Adam, cross-entropy.
- |w| <= 2 by clipping after every step (with Rf = 10k every weight resistor is >= 5k).
- Bias limits (Q4, derived): |b| <= 5 by clipping (R_bias = 25k / |b| >= 5k).
- A loss penalty when any internal signal node (x-bar, hidden pre-activation z, h,
  h-bar, y) nears the +/-1.5-unit limit (Q3; DR-6 exempts only the hidden op-amp's
  internal output pin, which is not a network node). DR-7: the penalty is computed
  on the inputs of all 150 flowers (cross-entropy uses only the training labels) and
  starts at 1.49, a guard band that absorbs the soft penalty's overshoot.
- Pruning: |w| < 0.02 and |b| < 0.05 are zeroed and held at zero by a mask while
  re-training; repeated until no further parameter falls under its threshold.
Run with `python -m kiris.train` (or `make train`) to write data/model/weights.json.
"""

import argparse
import subprocess
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import Tensor

from kiris import data, paths
from kiris import network as nw
from kiris import weights_file as wf

TIMEZONE = "America/New_York"


@dataclass(frozen=True)
class TrainConfig:
    """Training settings; the limits come from Q3 and Q4."""

    seed: int = 0
    learning_rate: float = 0.01
    epochs: int = 4000
    retrain_epochs: int = 2000
    max_prune_rounds: int = 5
    penalty_weight: float = 1000.0  # DR-7
    penalty_start: float = 1.49  # DR-7: 10 mV guard band inside the Q3 limit
    node_limit: float = nw.NODE_LIMIT  # Q3: checked on all 150 flowers after training
    weight_limit: float = 2.0  # Q4
    bias_limit: float = 5.0  # Q4 (derived)
    weight_prune: float = 0.02  # Q4: R_w would exceed 500k
    bias_prune: float = 0.05  # Q4 (derived): R_bias would exceed 500k


PARAM_NAMES = ("w1", "b1", "w2", "b2")
Params = dict[str, Tensor]


def init_params(seed: int) -> Params:
    """Uniform(+/-1/sqrt(fan_in)) initialisation, as torch.nn.Linear, from a seeded generator."""
    g = torch.Generator().manual_seed(seed)
    shapes = {
        "w1": ((nw.N_HIDDEN, nw.N_INPUTS), nw.N_INPUTS),
        "b1": ((nw.N_HIDDEN,), nw.N_INPUTS),
        "w2": ((nw.N_OUTPUTS, nw.N_HIDDEN), nw.N_HIDDEN),
        "b2": ((nw.N_OUTPUTS,), nw.N_HIDDEN),
    }
    params: Params = {}
    for name, (shape, fan_in) in shapes.items():
        bound = 1.0 / fan_in**0.5
        t = (torch.rand(shape, generator=g, dtype=torch.float64) * 2.0 - 1.0) * bound
        params[name] = t.requires_grad_(True)
    return params


def full_masks(params: Params) -> Params:
    """Masks that keep every parameter (1.0 = kept, 0.0 = pruned)."""
    return {k: torch.ones_like(v, dtype=torch.float64) for k, v in params.items()}


def forward_nodes(params: Params, x: Tensor) -> dict[str, Tensor]:
    """Every internal signal node held within the limit (Q3), plus y for the loss."""
    z = x @ params["w1"].T + params["b1"]
    h = torch.relu(z)
    y = h @ params["w2"].T + params["b2"]
    return {"xbar": -x, "z": z, "h": h, "hbar": -h, "y": y}


def node_penalty(nodes: dict[str, Tensor], limit: float) -> Tensor:
    """Mean over flowers of the summed squared excess of every node beyond +/-limit (Q4).

    Zero when every node is inside the limit.
    """
    excess = torch.cat([torch.relu(v.abs() - limit) for v in nodes.values()], dim=1)
    return (excess**2).sum(dim=1).mean()


def clip_and_mask_(params: Params, masks: Params, cfg: TrainConfig) -> None:
    """Q4: clip weights to +/-weight_limit, biases to +/-bias_limit, zero pruned entries."""
    with torch.no_grad():
        for name, p in params.items():
            limit = cfg.weight_limit if name.startswith("w") else cfg.bias_limit
            p.clamp_(-limit, limit)
            p.mul_(masks[name])


def prune(params: Params, masks: Params, cfg: TrainConfig) -> Params:
    """New masks: keep a parameter only if already kept and at or above its threshold (Q4)."""
    out: Params = {}
    for name, p in params.items():
        threshold = cfg.weight_prune if name.startswith("w") else cfg.bias_prune
        keep = (p.detach().abs() >= threshold).to(torch.float64)
        out[name] = masks[name] * keep
    return out


def fit(
    params: Params,
    masks: Params,
    x_train: Tensor,
    labels: Tensor,
    x_penalty: Tensor,
    cfg: TrainConfig,
    epochs: int,
) -> None:
    """Full-batch Adam on cross-entropy + node penalty, clipping and masking after each step.

    Cross-entropy uses (x_train, labels); the node penalty uses x_penalty, which
    is the inputs of all 150 flowers in S1 (DR-7).
    """
    opt = torch.optim.Adam(params.values(), lr=cfg.learning_rate)
    clip_and_mask_(params, masks, cfg)
    for _ in range(epochs):
        opt.zero_grad()
        y = forward_nodes(params, x_train)["y"]
        loss = torch.nn.functional.cross_entropy(y, labels)
        penalty = node_penalty(forward_nodes(params, x_penalty), cfg.penalty_start)
        loss = loss + cfg.penalty_weight * penalty
        loss.backward()  # type: ignore[no-untyped-call]  # torch leaves Tensor.backward unannotated
        for name, p in params.items():
            if p.grad is not None:
                p.grad.mul_(masks[name])
        opt.step()
        clip_and_mask_(params, masks, cfg)


def _same(a: Params, b: Params) -> bool:
    return all(torch.equal(a[k], b[k]) for k in PARAM_NAMES)


def train_params(
    x_train: Tensor, labels: Tensor, x_penalty: Tensor, cfg: TrainConfig
) -> tuple[Params, Params, int]:
    """Train, then prune and re-train until the masks stop changing.

    Returns (params, masks, prune rounds used). Raises RuntimeError if the masks
    are still changing after cfg.max_prune_rounds re-trainings.
    """
    torch.manual_seed(cfg.seed)
    params = init_params(cfg.seed)
    masks = full_masks(params)
    fit(params, masks, x_train, labels, x_penalty, cfg, cfg.epochs)
    for round_ in range(1, cfg.max_prune_rounds + 1):
        new = prune(params, masks, cfg)
        if _same(new, masks):
            return params, masks, round_ - 1
        masks = new
        fit(params, masks, x_train, labels, x_penalty, cfg, cfg.retrain_epochs)
    if not _same(prune(params, masks, cfg), masks):
        raise RuntimeError("pruning did not settle; a kept parameter is still under threshold")
    return params, masks, cfg.max_prune_rounds


def to_numpy(params: Params, masks: Params) -> tuple[nw.Network, wf.Masks]:
    """Convert trained tensors to the numpy Network and boolean masks."""

    def arr(k: str) -> nw.FloatArray:
        # Adding +0.0 turns the -0.0 left by masking into 0.0, so no pruned value carries a sign.
        return np.asarray(params[k].detach().numpy(), dtype=np.float64) + 0.0

    def msk(k: str) -> wf.BoolArray:
        return np.asarray(masks[k].numpy() > 0.5, dtype=np.bool_)

    net = nw.Network(w1=arr("w1"), b1=arr("b1"), w2=arr("w2"), b2=arr("b2"))
    return net, wf.Masks(w1=msk("w1"), b1=msk("b1"), w2=msk("w2"), b2=msk("b2"))


def train(cfg: TrainConfig) -> wf.ModelFile:
    """Run S1 training end to end and return the model with its results in `info`."""
    torch.use_deterministic_algorithms(True)
    iris = data.load()
    scaling = data.fit_scaling(iris.features)
    x_all = data.scale(iris.features, scaling)
    train_idx, test_idx = data.split(iris.labels, cfg.seed)
    x_t = torch.from_numpy(x_all[train_idx])
    y_t = torch.from_numpy(iris.labels[train_idx])
    params, masks, rounds = train_params(x_t, y_t, torch.from_numpy(x_all), cfg)
    net, bool_masks = to_numpy(params, masks)
    max_nodes = nw.max_abs_nodes(nw.forward(net, x_all))
    worst = max(max_nodes, key=lambda k: max_nodes[k])
    n_w_pruned = int((~bool_masks.w1).sum() + (~bool_masks.w2).sum())
    n_b_pruned = int((~bool_masks.b1).sum() + (~bool_masks.b2).sum())
    info: dict[str, wf.JsonValue] = {
        "training": {**asdict(cfg), "prune_rounds": rounds},
        "accuracy": {
            "train": nw.accuracy(net, x_all[train_idx], iris.labels[train_idx]),
            "test": nw.accuracy(net, x_all[test_idx], iris.labels[test_idx]),
            "all": nw.accuracy(net, x_all, iris.labels),
        },
        "max_abs_node": {
            "over": "all 150 flowers",
            "limit": cfg.node_limit,
            "within_limit": max_nodes[worst] <= cfg.node_limit,
            "overall": max_nodes[worst],
            "overall_node": worst,
            "per_node": dict(max_nodes),
        },
        "pruned": {"weights": n_w_pruned, "biases": n_b_pruned, "of_weights": 28, "of_biases": 7},
    }
    return wf.ModelFile(
        network=net,
        masks=bool_masks,
        scaling=scaling,
        feature_names=iris.feature_names,
        class_names=iris.class_names,
        seed=cfg.seed,
        train_indices=train_idx,
        test_indices=test_idx,
        info=info,
    )


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=paths.REPO_ROOT)
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> None:
    """Train with the default settings and write weights.json with provenance."""
    parser = argparse.ArgumentParser(description="Constrained training (S1); writes weights.json")
    parser.add_argument("--out", type=Path, default=paths.WEIGHTS_JSON)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args(argv)
    model = train(TrainConfig(seed=args.seed))
    provenance: dict[str, wf.JsonValue] = {
        "created": datetime.now(ZoneInfo(TIMEZONE)).isoformat(timespec="seconds"),
        "kiris_git": _git("rev-parse", "HEAD"),
        "kiris_git_dirty": bool(_git("status", "--porcelain", "--", "kiris")),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    model = replace(model, info={**provenance, **model.info})
    wf.save(model, args.out)
    acc, nodes, pruned = model.info["accuracy"], model.info["max_abs_node"], model.info["pruned"]
    print(f"wrote {args.out}")
    print(f"accuracy: {acc}")
    print(f"max |node|: {nodes}")
    print(f"pruned: {pruned}")


if __name__ == "__main__":
    main()
