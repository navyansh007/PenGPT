# makes landing/examples.json
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pengpt.chat import CKPT, PenGPT, Session

OUT = os.path.join(os.path.dirname(__file__), "..", "landing", "examples.json")

GALLERY = ["cat", "tree", "butterfly"]
HERO_PROMPT = 'draw a house, two trees and a sun and write "home"'
TRIES = 24


def normalize(strokes, size=100):
    pts = np.concatenate([np.asarray(s, dtype=float) for s in strokes])
    lo = pts.min(0)
    span = max(np.ptp(pts, 0).max(), 1e-6)
    out = []
    for s in strokes:
        p = (np.asarray(s, dtype=float) - lo) / span * size
        p += (size - np.ptp(pts, 0) / span * size) / 2
        out.append([[round(float(x), 1), round(float(y), 1)] for x, y in p])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    new = PenGPT(CKPT, seed=args.seed)
    data = {"gallery": []}

    for name in GALLERY:
        data["gallery"].append({"label": name, "strokes": normalize(new.draw(name, tries=TRIES))})

    session = Session(new, preview=False, autosave=False)
    session.handle(HERO_PROMPT)
    strokes, width, height = session.canvas.layout()
    data["hero"] = {"prompt": HERO_PROMPT, "width": width, "height": height,
                    "strokes": [[[round(float(x), 1), round(float(y), 1)] for x, y in s] for s in strokes]}

    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
