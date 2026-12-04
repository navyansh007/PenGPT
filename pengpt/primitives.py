"""Hand-drawn pen primitives: lines and arcs with a natural wobble.

All coordinates use y pointing down. Every primitive returns an (N, 2) array of
points that can be joined into strokes.
"""
import numpy as np


def line(x0, y0, x1, y1, n=None):
    """Samples points along a straight line.

    Args:
        x0: Start x.
        y0: Start y.
        x1: End x.
        y1: End y.
        n: Number of points. Chosen from the length when omitted.

    Returns:
        Array of shape (n, 2).
    """
    n = n or max(2, int(np.hypot(x1 - x0, y1 - y0) * 3) + 2)
    t = np.linspace(0, 1, n)[:, None]
    return np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t


def arc(cx, cy, rx, ry, a0, a1, n=None):
    """Samples points along an elliptical arc.

    Angles are in degrees, measured clockwise on screen from the positive x
    axis because y points down: -90 is the top and 90 is the bottom.

    Args:
        cx: Center x.
        cy: Center y.
        rx: Horizontal radius.
        ry: Vertical radius.
        a0: Start angle in degrees.
        a1: End angle in degrees; may be smaller than ``a0`` to go the other way.
        n: Number of points. Chosen from the arc length when omitted.

    Returns:
        Array of shape (n, 2).
    """
    n = n or max(4, int(abs(a1 - a0) / 360 * 2 * np.pi * max(rx, ry) * 3) + 4)
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


def wobble(points, amount, rng):
    """Adds smooth low-frequency noise so a stroke looks drawn by hand.

    Args:
        points: Array of shape (N, 2).
        amount: Noise size in the same units as ``points``.
        rng: ``numpy.random.Generator``.

    Returns:
        A new array of shape (N, 2).
    """
    if len(points) < 3 or amount <= 0:
        return points.copy()
    noise = rng.normal(0, 1, (len(points), 2)).cumsum(0)
    k = np.ones(5) / 5
    noise = np.stack([np.convolve(noise[:, i], k, mode="same") for i in range(2)], 1)
    noise -= np.linspace(noise[0], noise[-1], len(points))
    span = np.abs(noise).max() or 1.0
    return points + noise / span * amount


def parse(spec):
    """Builds strokes from a compact primitive description.

    Strokes are separated by ``|`` and primitives inside a stroke by ``;``.
    ``L x0 y0 x1 y1`` is a line and ``A cx cy rx ry a0 a1`` is an arc.
    Primitives in one stroke are joined without lifting the pen.

    Args:
        spec: Description string, e.g. ``"L 0 0 4 0 | A 2 3 2 3 0 360"``.

    Returns:
        List of (N, 2) arrays, one per stroke.
    """
    strokes = []
    for stroke in spec.split("|"):
        parts = []
        for op in stroke.split(";"):
            tok = op.split()
            if not tok:
                continue
            vals = [float(v) for v in tok[1:]]
            parts.append(line(*vals) if tok[0] == "L" else arc(*vals))
        if parts:
            strokes.append(np.concatenate(parts))
    return strokes
