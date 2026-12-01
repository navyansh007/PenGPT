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


