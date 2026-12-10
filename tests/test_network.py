"""The abstract network (model level M1): node values, prediction, node names."""

import numpy as np

from kiris import network as nw


def _net() -> nw.Network:
    w1 = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 2.0, -2.0]]
    )
    w2 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    return nw.Network(w1=w1, b1=np.array([0.0, 0.1, -0.2, 0.0]), w2=w2, b2=np.array([0, 0, 0.3]))


def test_forward_by_hand() -> None:
    nodes = nw.forward(_net(), np.array([[0.5, 0.5, 0.25, 0.5]]))
    np.testing.assert_allclose(nodes.z[0], [0.5, -0.4, 0.3, -0.5])
    np.testing.assert_allclose(nodes.h[0], [0.5, 0.0, 0.3, 0.0])
    np.testing.assert_allclose(nodes.y[0], [0.5, 0.0, 0.6])
    np.testing.assert_allclose(nodes.xbar, -nodes.x)
    np.testing.assert_allclose(nodes.hbar, -nodes.h)
    assert nw.predict(nodes.y).tolist() == [2]


def test_node_names() -> None:
    names = nw.forward(_net(), np.zeros((2, 4))).named()
    assert list(names)[:3] == ["x1", "x1bar", "x2"]
    assert {"x3bar", "z2", "h4", "h4bar", "y1", "y3"} <= set(names)
    assert len(names) == 4 * 2 + 4 * 3 + 3
    limited = nw.forward(_net(), np.zeros((2, 4))).limited()
    assert "x1" not in limited
    assert "x1bar" in limited


def test_shape_checked() -> None:
    try:
        nw.Network(w1=np.zeros((4, 3)), b1=np.zeros(4), w2=np.zeros((3, 4)), b2=np.zeros(3))
    except ValueError:
        return
    raise AssertionError("bad shape accepted")
