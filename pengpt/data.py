"""Download a small slice of Google's Quick, Draw! dataset and turn it into training tensors.

Each Quick, Draw! drawing is a list of hand-drawn pen strokes (lines and curves),
recorded as point lists on a 256x256 canvas. We convert them to the "stroke-3"
format: one row per point = (dx, dy, pen_lifted_after_this_point).

Usage:
    python -m pengpt.data --per-class 1500
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import torch

# A small, varied set: basic hand-drawn shapes + everyday objects.
CATEGORIES = [
    # primitive shapes / strokes
    "line", "circle", "square", "triangle", "hexagon", "star", "diamond", "zigzag", "squiggle",
    # objects
    "cat", "dog", "fish", "bird", "butterfly", "house", "tree", "flower", "sun", "moon",
    "cloud", "rainbow", "lightning", "mountain", "car", "sailboat", "airplane", "apple",
    "cup", "key", "umbrella", "clock", "snowman", "smiley face",
]

URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED = os.path.join(DATA_DIR, "processed.pt")
MAX_LEN = 120  # drawings with more points than this are skipped


def download(category, n):
    """Stream the category file and keep only the first n recognized drawings (no full download)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{category}.ndjson")
    if os.path.exists(path):
        with open(path) as f:
            if sum(1 for _ in f) >= n:
                return path
    url = URL.format(urllib.parse.quote(category))
    kept = 0
    with urllib.request.urlopen(url, timeout=60) as resp, open(path, "w") as out:
        for line in resp:
            rec = json.loads(line)
            if not rec.get("recognized"):
                continue
            out.write(json.dumps({"drawing": rec["drawing"]}) + "\n")
            kept += 1
            if kept >= n:
                break
    return path


def drawing_to_stroke3(drawing):
    """[[xs, ys], ...] -> (N, 3) array of (dx, dy, pen_lift)."""
    pts = []
    for xs, ys in drawing:
        for i, (x, y) in enumerate(zip(xs, ys)):
            pts.append((x, y, 1.0 if i == len(xs) - 1 else 0.0))
    pts = np.asarray(pts, dtype=np.float32)
    out = np.zeros_like(pts)
    out[1:, :2] = pts[1:, :2] - pts[:-1, :2]
    out[:, 2] = pts[:, 2]
    return out


def build(per_class):
    seqs, labels = [], []
    for ci, cat in enumerate(CATEGORIES):
        path = download(cat, per_class)
        n = 0
        with open(path) as f:
            for line in f:
                s = drawing_to_stroke3(json.loads(line)["drawing"])
                if 5 <= len(s) <= MAX_LEN:
                    seqs.append(s)
                    labels.append(ci)
                    n += 1
                if n >= per_class:
                    break
        print(f"  {cat:<12} {n} drawings")
    # one global scale factor so offsets are roughly unit-variance
    scale = float(np.concatenate([s[:, :2] for s in seqs]).std())
    seqs = [np.concatenate([s[:, :2] / scale, s[:, 2:]], 1) for s in seqs]
    torch.save({"seqs": seqs, "labels": labels, "categories": CATEGORIES,
                "scale": scale, "max_len": MAX_LEN}, PROCESSED)
    print(f"Saved {len(seqs)} drawings -> {PROCESSED} (offset scale {scale:.2f})")


