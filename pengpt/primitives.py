"""Hand-drawn pen primitives: lines and arcs with a natural wobble."""
import numpy as np


def line(x0, y0, x1, y1, n=None):
    """Samples points along a straight line."""
    n = n or max(2, int(np.hypot(x1 - x0, y1 - y0) * 3) + 2)
    t = np.linspace(0, 1, n)[:, None]
    return np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t


def arc(cx, cy, rx, ry, a0, a1, n=None):
    """Samples points along an elliptical arc."""
    n = n or max(4, int(abs(a1 - a0) / 360 * 2 * np.pi * max(rx, ry) * 3) + 4)
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


def wobble(points, amount, rng):
    """Adds smooth low-frequency noise so a stroke looks drawn by hand."""
    if len(points) < 3 or amount <= 0:
        return points.copy()
    noise = rng.normal(0, 1, (len(points), 2)).cumsum(0)
    k = np.ones(5) / 5
    noise = np.stack([np.convolve(noise[:, i], k, mode="same") for i in range(2)], 1)
    noise -= np.linspace(noise[0], noise[-1], len(points))
    span = np.abs(noise).max() or 1.0
    return points + noise / span * amount


def parse(spec):
    """Builds strokes from a compact primitive description."""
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
