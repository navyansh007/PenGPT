"""Quick, Draw! dataset download and preprocessing.

Each Quick, Draw! drawing is a list of hand-drawn pen strokes recorded as integer
points on a 256x256 canvas. Drawings are stored compactly as padded ``uint8``
arrays of absolute points (x, y, pen_lifted); pen offsets are computed per
batch on the training device.

Example:
    $ python -m pengpt.data --per-class 3000
    $ python -m pengpt.data --categories all --per-class 20000 --workers 8
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from multiprocessing import Pool

import numpy as np
import torch

CATEGORIES = [
    "line", "circle", "square", "triangle", "hexagon", "star", "diamond", "zigzag", "squiggle",
    "cat", "dog", "fish", "bird", "butterfly", "house", "tree", "flower", "sun", "moon",
    "cloud", "rainbow", "lightning", "mountain", "car", "sailboat", "airplane", "apple",
    "cup", "key", "umbrella", "clock", "snowman", "smiley face",
]

URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"
CATEGORIES_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED = os.environ.get("PENGPT_DATA", os.path.join(DATA_DIR, "processed.pt"))
MAX_LEN = 120


def all_categories():
    """Fetches the full list of 345 Quick, Draw! categories.

    Returns:
        List of category names in the official order.
    """
    with urllib.request.urlopen(CATEGORIES_URL, timeout=60) as resp:
        return [c.strip() for c in resp.read().decode().splitlines() if c.strip()]


def drawing_to_points(drawing):
    """Converts a Quick, Draw! drawing to absolute points.

    Args:
        drawing: List of strokes, each ``[xs, ys]`` with values in 0..255.

    Returns:
        ``uint8`` array of shape (N, 3) with rows (x, y, pen_lifted), where
        pen_lifted is 1 on the last point of each stroke.
    """
    pts = []
    for xs, ys in drawing:
        for i, (x, y) in enumerate(zip(xs, ys)):
            pts.append((x, y, 1 if i == len(xs) - 1 else 0))
    return np.clip(np.asarray(pts, dtype=np.int32), 0, 255).astype(np.uint8)


def points_to_strokes(points):
    """Splits absolute points into separate pen strokes.

    Args:
        points: Array of shape (N, 3) with rows (x, y, pen_lifted).

    Returns:
        List of float arrays of shape (K, 2).
    """
    points = np.asarray(points, dtype=np.float32)
    ends = np.flatnonzero(points[:, 2] > 0.5)
    strokes, start = [], 0
    for e in ends:
        strokes.append(points[start:e + 1, :2])
        start = e + 1
    if start < len(points):
        strokes.append(points[start:, :2])
    return [s for s in strokes if len(s)]


def _lines(category, cache):
    """Yields raw ndjson lines for a category from the cache or the network.

    Args:
        category: Category name.
        cache: Whether to read and write a local copy in ``data/raw``.

    Yields:
        Lines as bytes.
    """
    path = os.path.join(RAW_DIR, f"{category}.ndjson")
    if cache and os.path.exists(path):
        with open(path, "rb") as f:
            yield from f
        return
    url = URL.format(urllib.parse.quote(category))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                yield from resp
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch_category(job):
    """Downloads and converts the first usable drawings of one category.

    Only drawings the game recognized and with at most ``max_len`` points are
    kept. Reading stops as soon as ``n`` drawings are collected.

    Args:
        job: Tuple ``(category, n, max_len, cache)``.

    Returns:
        Tuple ``(category, points, lengths)`` with ``points`` of shape
        (kept, max_len, 3) as ``uint8`` and ``lengths`` as ``int16``.
    """
    category, n, max_len, cache = job
    points = np.zeros((n, max_len, 3), dtype=np.uint8)
    lengths = np.zeros(n, dtype=np.int16)
    kept, out = 0, None
    path = os.path.join(RAW_DIR, f"{category}.ndjson")
    lines = _lines(category, cache)
    if cache and not os.path.exists(path):
        os.makedirs(RAW_DIR, exist_ok=True)
        out = open(path + ".part", "wb")
    try:
        for line in lines:
            rec = json.loads(line)
            if not rec.get("recognized", True):
                continue
            p = drawing_to_points(rec["drawing"])
            if not 2 <= len(p) <= max_len:
                continue
            points[kept, :len(p)] = p
            lengths[kept] = len(p)
            kept += 1
            if out:
                out.write(json.dumps({"drawing": rec["drawing"]}).encode() + b"\n")
            if kept >= n:
                break
        if out:
            out.close()
            os.replace(path + ".part", path)
            out = None
    finally:
        if out:
            out.close()
    return category, points[:kept], lengths[:kept]


def offset_scale(points, lengths, sample=200_000, seed=0):
    """Estimates the standard deviation of pen offsets.

    Args:
        points: ``uint8`` array of shape (N, T, 3).
        lengths: Number of real points per drawing.
        sample: Number of drawings to use.
        seed: Random seed for picking drawings.

    Returns:
        The offset scale as a float.
    """
    idx = np.random.default_rng(seed).permutation(len(points))[:sample]
    deltas = [np.diff(points[i, :lengths[i], :2].astype(np.float32), axis=0) for i in idx]
    return float(np.concatenate([d for d in deltas if len(d)]).std())


def build(categories, per_class, workers=4, out=PROCESSED, cache=True, max_len=MAX_LEN):
    """Downloads every category in parallel and saves one compact dataset file.

    Args:
        categories: Category names to fetch.
        per_class: Number of drawings to keep for each category.
        workers: Number of parallel download processes.
        out: Output ``.pt`` path.
        cache: Whether to keep raw ndjson copies in ``data/raw``.
        max_len: Longest drawing to keep, in points.
    """
    t0 = time.time()
    jobs = [(c, per_class, max_len, cache) for c in categories]
    results = {}
    with Pool(workers) as pool:
        for i, (cat, pts, lens) in enumerate(pool.imap_unordered(fetch_category, jobs), 1):
            results[cat] = (pts, lens)
            print(f"  [{i:3d}/{len(jobs)}] {cat:<24} {len(pts):6d} drawings  {time.time() - t0:5.0f}s",
                  flush=True)
    points = np.concatenate([results[c][0] for c in categories])
    lengths = np.concatenate([results[c][1] for c in categories])
    labels = np.concatenate([np.full(len(results[c][0]), i, dtype=np.int16)
                             for i, c in enumerate(categories)])
    scale = offset_scale(points, lengths)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"points": torch.from_numpy(points), "lengths": torch.from_numpy(lengths),
                "labels": torch.from_numpy(labels), "categories": list(categories),
                "scale": scale, "max_len": max_len, "per_class": per_class}, out)
    size = points.nbytes / 1e9
    print(f"Saved {len(points)} drawings ({size:.2f} GB) -> {out} (offset scale {scale:.2f}, "
          f"{time.time() - t0:.0f}s)")


def stroke5_batch(points, lengths, scale):
    """Builds a stroke-5 training batch from compact absolute points.

    Stroke-5 rows are (dx, dy, pen_down, pen_up, end_of_drawing). A start
    token is prepended and the batch is trimmed to its longest drawing plus
    one end-of-drawing row.

    Args:
        points: ``uint8`` tensor of shape (B, T, 3).
        lengths: Tensor of real point counts, shape (B,).
        scale: Offset scale to divide by.

    Returns:
        Tuple ``(x, lengths)`` with ``x`` of shape (B, Tb + 2, 5) where ``Tb`` is
        the longest drawing in the batch.
    """
    lengths = lengths.long()
    Tb = int(lengths.max())
    p = points[:, :Tb].float()
    B = p.size(0)
    valid = torch.arange(Tb, device=p.device)[None] < lengths[:, None]
    x = torch.zeros(B, Tb + 2, 5, device=p.device)
    x[:, 0, 2] = 1.0
    x[:, 2:Tb + 1, :2] = (p[:, 1:, :2] - p[:, :-1, :2]) / scale
    x[:, 1:Tb + 1, :2] *= valid[..., None]
    lift = p[..., 2] * valid
    x[:, 1:Tb + 1, 3] = lift
    x[:, 1:Tb + 1, 2] = valid.float() - lift
    x[:, 1:Tb + 1, 4] = (~valid).float()
    x[:, Tb + 1, 4] = 1.0
    return x, lengths


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Download and preprocess Quick, Draw! data.")
    ap.add_argument("--categories", default="default",
                    help="'default' (33 subjects), 'all' (345) or a comma-separated list")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N categories")
    ap.add_argument("--per-class", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=PROCESSED)
    ap.add_argument("--no-cache", action="store_true", help="do not keep raw files in data/raw")
    args = ap.parse_args(argv)
    if args.categories == "default":
        cats = CATEGORIES
    elif args.categories == "all":
        cats = all_categories()
    else:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    if args.limit:
        cats = cats[:args.limit]
    print(f"Fetching {args.per_class} drawings x {len(cats)} categories from Quick, Draw!", flush=True)
    build(cats, args.per_class, args.workers, args.out, cache=not args.no_cache)


if __name__ == "__main__":
    main()
