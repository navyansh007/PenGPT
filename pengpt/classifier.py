"""Sketch classifier used to judge and pick generated drawings.

Drawings are rasterized to small grayscale images and classified by a compact
CNN trained on real Quick, Draw! sketches. The same rasterization is used for
generated drawings, so the classifier's confidence measures how recognizable a
drawing is.

Example:
    $ python -m pengpt.classifier --per-class 1000 --epochs 10
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .data import PROCESSED, ROOT, points_to_strokes
from .train import default_device

CLASSIFIER = os.path.join(ROOT, "checkpoints", "classifier.pt")
SIZE = 64
LINE_WIDTH = 2


def rasterize(strokes, size=SIZE, line_width=LINE_WIDTH, margin=4):
    """Draws strokes into a square image, scaled to fit with their aspect kept.

    Args:
        strokes: List of (N, 2) point arrays in any units.
        size: Image side in pixels.
        line_width: Pen width in pixels.
        margin: Empty border in pixels.

    Returns:
        ``uint8`` array of shape (size, size); ink is 255 on a 0 background.
    """
    img = Image.new("L", (size, size), 0)
    strokes = [np.asarray(s, dtype=np.float32) for s in strokes if len(s)]
    if not strokes:
        return np.asarray(img)
    pts = np.concatenate(strokes)
    lo, span = pts.min(0), np.maximum(np.ptp(pts, 0), 1e-6)
    s = (size - 2 * margin - 1) / span.max()
    off = margin + ((size - 2 * margin - 1) - span * s) / 2
    d = ImageDraw.Draw(img)
    for st in strokes:
        p = [tuple(q) for q in (st - lo) * s + off]
        if len(p) == 1:
            d.point(p, fill=255)
        else:
            d.line(p, fill=255, width=line_width)
    return np.asarray(img)


def _raster_job(args):
    """Rasterizes one compact drawing; used by the worker pool.

    Args:
        args: Tuple ``(points, length)``.

    Returns:
        ``uint8`` image array.
    """
    points, length = args
    return rasterize(points_to_strokes(points[:length]))


def _block(cin, cout):
    """Two 3x3 convolutions with batch norm, then 2x downsampling.

    Args:
        cin: Input channels.
        cout: Output channels.

    Returns:
        ``nn.Sequential`` block.
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SketchClassifier(nn.Module):
    """Compact CNN for 64x64 sketch images.

    Args:
        n_classes: Number of categories.
        width: Channels in the first block; doubled in each later block.
    """

    def __init__(self, n_classes, width=32):
        super().__init__()
        self.config = dict(n_classes=n_classes, width=width)
        w = width
        self.features = nn.Sequential(_block(1, w), _block(w, 2 * w), _block(2 * w, 4 * w),
                                      _block(4 * w, 8 * w))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(8 * w, n_classes))

    def forward(self, x):
        """Classifies a batch of images.

        Args:
            x: Float tensor of shape (B, 1, H, W) with ink near 1.

        Returns:
            Logits of shape (B, n_classes).
        """
        return self.head(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


def load_classifier(path=CLASSIFIER, device="cpu"):
    """Loads a trained classifier.

    Args:
        path: Checkpoint written by this module.
        device: Torch device.

    Returns:
        Tuple ``(model, checkpoint_dict)``.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SketchClassifier(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def classify(model, drawings, batch=256):
    """Returns class probabilities for drawings.

    Args:
        model: A :class:`SketchClassifier`.
        drawings: List of drawings, each a list of (N, 2) stroke arrays.
        batch: Images per forward pass.

    Returns:
        Float array of shape (len(drawings), n_classes).
    """
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(drawings), batch):
        imgs = np.stack([rasterize(d) for d in drawings[i:i + batch]])
        x = torch.from_numpy(imgs).to(dev).float().div_(255).unsqueeze(1)
        out.append(F.softmax(model(x).float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config["n_classes"]))


def _images(d, idx, workers):
    """Rasterizes dataset drawings in parallel.

    Args:
        d: Dataset dictionary from :mod:`pengpt.data`.
        idx: Indices to rasterize.
        workers: Number of processes.

    Returns:
        ``uint8`` array of shape (len(idx), SIZE, SIZE).
    """
    points, lengths = d["points"].numpy(), d["lengths"].numpy()
    jobs = ((points[i], int(lengths[i])) for i in idx)
    with Pool(workers) as pool:
        return np.stack(list(pool.imap(_raster_job, jobs, chunksize=512)))


def split(labels, per_class, val_per_class, seed=0):
    """Picks balanced train and validation indices per class.

    Validation drawings are taken from the end of each class so they are
    unlikely to overlap the generator's own random validation split.

    Args:
        labels: Integer label array.
        per_class: Training drawings per class.
        val_per_class: Validation drawings per class.
        seed: Random seed.

    Returns:
        Tuple ``(train_idx, val_idx)``.
    """
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        val.append(idx[-val_per_class:])
        rest = idx[:-val_per_class]
        train.append(rng.permutation(rest)[:per_class])
    return np.concatenate(train), np.concatenate(val)


def main(argv=None):
    """Trains the classifier on real sketches and reports validation accuracy.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Train the PenGPT sketch classifier.")
    ap.add_argument("--data", default=PROCESSED)
    ap.add_argument("--out", default=CLASSIFIER)
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--val-per-class", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    dev, amp = args.device, args.device == "cuda"
    d = torch.load(args.data, weights_only=False)
    labels = d["labels"].numpy().astype(np.int64)
    tr, va = split(labels, args.per_class, args.val_per_class)
    t0 = time.time()
    xtr = torch.from_numpy(_images(d, tr, args.workers)).to(dev)
    xva = torch.from_numpy(_images(d, va, args.workers)).to(dev)
    ytr, yva = torch.from_numpy(labels[tr]).to(dev), torch.from_numpy(labels[va]).to(dev)
    print(f"Rasterized {len(tr)} train / {len(va)} val sketches in {time.time() - t0:.0f}s", flush=True)

    model = SketchClassifier(len(d["categories"]), args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def prep(x, aug):
        x = x.float().div_(255).unsqueeze(1)
        if aug:
            dx, dy = np.random.randint(-3, 4, 2)
            x = torch.roll(x, (int(dy), int(dx)), (2, 3))
            if np.random.rand() < 0.5:
                x = x.flip(3)
        return x

    def evaluate():
        model.eval()
        correct = top3 = 0
        with torch.no_grad():
            for i in range(0, len(va), 1024):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    logits = model(prep(xva[i:i + 1024], False))
                t = logits.float().topk(3, -1).indices
                y = yva[i:i + 1024]
                correct += (t[:, 0] == y).sum().item()
                top3 += (t == y[:, None]).any(1).sum().item()
        return correct / len(va), top3 / len(va)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(tr), device=dev)
        tot = 0.0
        for i in range(0, len(tr), args.batch):
            b = perm[i:i + args.batch]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(prep(xtr[b], True)).float(), ytr[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b)
        acc, acc3 = evaluate()
        print(f"epoch {ep:2d}  loss {tot / len(tr):.3f}  val top-1 {acc:.1%}  top-3 {acc3:.1%}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if acc > best:
            best = acc
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save({"config": model.config, "state_dict": model.state_dict(),
                        "categories": d["categories"], "size": SIZE, "line_width": LINE_WIDTH,
                        "val_top1": acc, "val_top3": acc3}, args.out)
    print(f"best val top-1 {best:.1%}, saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
