"""Quick, Draw! dataset download and preprocessing.

Each Quick, Draw! drawing is a list of hand-drawn pen strokes recorded as point
lists on a 256x256 canvas. This module streams a small slice of the dataset and
converts the drawings into stroke-3 sequences of (dx, dy, pen_lifted).

Example:
    $ python -m pengpt.data --per-class 1500
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import torch

CATEGORIES = [
    "line", "circle", "square", "triangle", "hexagon", "star", "diamond", "zigzag", "squiggle",
    "cat", "dog", "fish", "bird", "butterfly", "house", "tree", "flower", "sun", "moon",
    "cloud", "rainbow", "lightning", "mountain", "car", "sailboat", "airplane", "apple",
    "cup", "key", "umbrella", "clock", "snowman", "smiley face",
]

URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED = os.path.join(DATA_DIR, "processed.pt")
MAX_LEN = 120


def download(category, n):
    """Streams a category file and keeps its first ``n`` recognized drawings.

    The remote files are large, so the download stops as soon as enough
    drawings have been read. A cached file with enough drawings is reused.

    Args:
        category: Quick, Draw! category name, e.g. ``"cat"``.
        n: Number of recognized drawings to keep.

    Returns:
        Path to the local ndjson file.
    """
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
    """Converts a Quick, Draw! drawing to stroke-3 format.

    Args:
        drawing: List of strokes, each ``[xs, ys]``.

    Returns:
        Float32 array of shape (N, 3) with rows (dx, dy, pen_lifted), where
        pen_lifted is 1 on the last point of each stroke.
    """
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
    """Downloads every category and saves normalized stroke-3 sequences.

    Offsets are divided by one global standard deviation so they are roughly
    unit-variance. The result is written to ``data/processed.pt``.

    Args:
        per_class: Number of drawings to keep for each category.
    """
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
    scale = float(np.concatenate([s[:, :2] for s in seqs]).std())
    seqs = [np.concatenate([s[:, :2] / scale, s[:, 2:]], 1) for s in seqs]
    torch.save({"seqs": seqs, "labels": labels, "categories": CATEGORIES,
                "scale": scale, "max_len": MAX_LEN}, PROCESSED)
    print(f"Saved {len(seqs)} drawings -> {PROCESSED} (offset scale {scale:.2f})")


def to_stroke5(seqs, max_len):
    """Pads stroke-3 sequences into a stroke-5 batch with a start token.

    Stroke-5 rows are (dx, dy, pen_down, pen_up, end_of_drawing).

    Args:
        seqs: List of stroke-3 arrays.
        max_len: Length every sequence is padded to.

    Returns:
        A tuple ``(x, lengths)`` where ``x`` has shape (B, max_len + 1, 5) and
        ``lengths`` holds the number of real points in each sequence.
    """
    B = len(seqs)
    x = torch.zeros(B, max_len + 1, 5)
    x[:, 0, 2] = 1.0
    lengths = torch.zeros(B, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s)
        s = torch.from_numpy(np.asarray(s, dtype=np.float32))
        x[i, 1:n + 1, :2] = s[:, :2]
        x[i, 1:n + 1, 3] = s[:, 2]
        x[i, 1:n + 1, 2] = 1 - s[:, 2]
        x[i, n + 1:, 4] = 1.0
        lengths[i] = n
    return x, lengths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download and preprocess Quick, Draw! data.")
    ap.add_argument("--per-class", type=int, default=1500)
    args = ap.parse_args()
    print(f"Fetching {args.per_class} drawings x {len(CATEGORIES)} categories from Quick, Draw!")
    build(args.per_class)
