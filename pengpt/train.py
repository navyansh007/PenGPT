"""Training script for PenGPT.

Example:
    $ python -m pengpt.train --epochs 30
"""
import argparse
import os
import random
import time

import numpy as np
import torch

from .data import PROCESSED, ROOT, to_stroke5
from .model import PenGPT, loss_fn

CKPT = os.path.join(ROOT, "checkpoints", "pengpt.pt")


def augment(x):
    """Randomly stretches each drawing in a stroke-5 batch along each axis.

    Args:
        x: Stroke-5 tensor of shape (B, T, 5).

    Returns:
        A stretched copy of ``x``.
    """
    x = x.clone()
    x[..., :2] *= torch.empty(x.size(0), 1, 2, device=x.device).uniform_(0.85, 1.15)
    return x


def default_device():
    """Picks the fastest available torch device.

    Returns:
        ``"cuda"``, ``"mps"`` or ``"cpu"``.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    """Trains the model and saves the best checkpoint by validation loss."""
    ap = argparse.ArgumentParser(description="Train PenGPT.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=CKPT)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    d = torch.load(PROCESSED, weights_only=False)
    seqs, labels, max_len = d["seqs"], d["labels"], d["max_len"]
    idx = list(range(len(seqs)))
    random.shuffle(idx)
    n_val = max(1, len(idx) // 20)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X, L = to_stroke5(seqs, max_len)
    X, L = X.to(args.device), L.to(args.device)
    Y = torch.tensor(labels, device=args.device)

    model = PenGPT(len(d["categories"]), hidden=args.hidden).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(train_idx)} train / {len(val_idx)} val drawings, {n_params / 1e6:.2f}M params")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def batch_loss(ids, aug):
        ids = torch.as_tensor(ids, device=args.device)
        x = augment(X[ids]) if aug else X[ids]
        y, _ = model(x[:, :-1], Y[ids])
        return loss_fn(model, y, x[:, 1:], L[ids])

    best = float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_idx)
        t0, tot, nb = time.time(), 0.0, 0
        for b in range(0, len(train_idx), args.batch):
            loss, _, _ = batch_loss(train_idx[b:b + args.batch], aug=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vals = [batch_loss(val_idx[b:b + 512], aug=False) for b in range(0, len(val_idx), 512)]
        v = sum(l.item() for l, _, _ in vals) / len(vals)
        print(f"epoch {ep:2d}  train {tot / nb:.3f}  val {v:.3f}  "
              f"(offset {np.mean([o for _, o, _ in vals]):.3f}, pen {np.mean([p for _, _, p in vals]):.3f})"
              f"  {time.time() - t0:.0f}s")
        if v < best:
            best = v
            torch.save({"config": model.config, "state_dict": model.state_dict(),
                        "categories": d["categories"], "scale": d["scale"], "max_len": max_len}, args.out)
    print(f"best val loss {best:.3f}, saved -> {args.out}")


if __name__ == "__main__":
    main()
