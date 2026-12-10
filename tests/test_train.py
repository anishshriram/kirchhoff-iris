"""Q4 training mechanics: penalty, clipping, pruning, masks, repeatability."""

import numpy as np
import torch

from kiris import train as tr

CFG = tr.TrainConfig()


def _params(values: dict[str, list[float] | list[list[float]]]) -> tr.Params:
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in values.items()}


def test_penalty_zero_inside_limit_positive_outside() -> None:
    inside = {"y": torch.tensor([[1.49, -1.49, 0.0]], dtype=torch.float64)}
    assert tr.node_penalty(inside, 1.49).item() == 0.0
    outside = {"y": torch.tensor([[1.59, 0.0, -1.69]], dtype=torch.float64)}
    assert abs(tr.node_penalty(outside, 1.49).item() - (0.1**2 + 0.2**2)) < 1e-12


def test_penalty_counts_every_node_group() -> None:
    nodes = tr.forward_nodes(
        _params({"w1": [[2.0] * 4] * 4, "b1": [0.0] * 4, "w2": [[0.0] * 4] * 3, "b2": [0.0] * 3}),
        torch.ones((1, 4), dtype=torch.float64),
    )
    assert set(nodes) == {"xbar", "z", "h", "hbar", "y"}
    # z = h = 8, hbar = -8 for four neurons each: 12 nodes at 6.5 beyond the limit.
    assert abs(tr.node_penalty(nodes, 1.5).item() - 12 * 6.5**2) < 1e-9


def test_clip_and_mask() -> None:
    p = _params({"w1": [[3.0, -2.5, 0.5, 1.0]], "b1": [6.0, -7.0], "w2": [[1.0]], "b2": [0.3]})
    m = {k: torch.ones_like(v) for k, v in p.items()}
    m["w1"][0, 3] = 0.0
    tr.clip_and_mask_(p, m, CFG)
    assert p["w1"].tolist() == [[2.0, -2.0, 0.5, 0.0]]
    assert p["b1"].tolist() == [5.0, -5.0]


def test_prune_thresholds_are_inclusive_keep() -> None:
    p = _params({"w1": [[0.02, -0.0199, 0.5]], "b1": [0.05, -0.0499], "w2": [[1.0]], "b2": [0.0]})
    m = tr.prune(p, {k: torch.ones_like(v) for k, v in p.items()}, CFG)
    assert m["w1"].tolist() == [[1.0, 0.0, 1.0]]
    assert m["b1"].tolist() == [1.0, 0.0]
    assert m["b2"].tolist() == [0.0]


def test_prune_never_restores_a_pruned_parameter() -> None:
    p = _params({"w1": [[1.0]], "b1": [1.0], "w2": [[1.0]], "b2": [1.0]})
    m = {k: torch.ones_like(v) for k, v in p.items()}
    m["w2"][0, 0] = 0.0
    assert tr.prune(p, m, CFG)["w2"].tolist() == [[0.0]]


def _short() -> tr.TrainConfig:
    return tr.TrainConfig(epochs=60, retrain_epochs=30, max_prune_rounds=5)


def test_masked_weights_stay_zero_while_training() -> None:
    torch.manual_seed(0)
    x = torch.rand((20, 4), dtype=torch.float64) * 2 - 1
    labels = torch.arange(20) % 3
    params = tr.init_params(0)
    masks = tr.full_masks(params)
    masks["w1"][1, 2] = 0.0
    masks["b2"][0] = 0.0
    tr.fit(params, masks, x, labels, x, _short(), 50)
    assert params["w1"][1, 2].item() == 0.0
    assert params["b2"][0].item() == 0.0
    assert params["w1"].abs().max().item() <= 2.0


def test_training_is_repeatable_and_respects_limits() -> None:
    a = tr.train(_short())
    b = tr.train(_short())
    for name in ("w1", "b1", "w2", "b2"):
        wa, wb = getattr(a.network, name), getattr(b.network, name)
        assert (wa == wb).all()
        kept = wa[getattr(a.masks, name)]
        pruned = wa[~getattr(a.masks, name)]
        assert (pruned == 0.0).all()
        assert not np.signbit(pruned).any()
        limit, floor = (2.0, 0.02) if name.startswith("w") else (5.0, 0.05)
        assert (abs(kept) <= limit).all()
        assert (abs(kept) >= floor).all()
