"""Training script for PenGPT.

Batches group drawings of similar length so little time is spent on padding.
On CUDA, training uses mixed precision. A time budget can be given; after the
first epoch the number of epochs is fitted to it and the cosine learning-rate
schedule is stretched to match, so training ends annealed instead of cut off.

Example:
    $ python -m pengpt.train --epochs 30
    $ python -m pengpt.train --data /tmp/full.pt --hidden 1024 --n-mix 20 --hours 9.5
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch

from .data import PROCESSED, ROOT, stroke5_batch
from .model import PenGPT, loss_fn

CKPT = os.path.join(ROOT, "checkpoints", "pengpt.pt")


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


def bucket_batches(lengths, batch, rng):
    """Splits indices into batches of drawings with similar length.

    Args:
        lengths: Array of drawing lengths.
        batch: Batch size.
        rng: ``numpy.random.Generator``.

    Returns:
        List of index arrays in random order.
    """
    keys = lengths + rng.uniform(0, 6, len(lengths))
    order = np.argsort(keys, kind="stable")
    batches = [order[i:i + batch] for i in range(0, len(order), batch)]
    rng.shuffle(batches)
    return batches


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


def save(path, model, d, n_train, extra=None):
    """Writes a checkpoint that :func:`pengpt.model.load` can read.

    Args:
        path: Output path.
        model: The model to save.
        d: Dataset dictionary.
        n_train: Number of training drawings.
        extra: Optional additional entries, e.g. optimizer state.
    """
    ckpt = {"config": model.config, "state_dict": model.state_dict(),
            "categories": d["categories"], "scale": d["scale"], "max_len": d["max_len"],
            "n_train": n_train, "per_class": d.get("per_class")}
    ckpt.update(extra or {})
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def main(argv=None):
    """Trains the model and saves the best checkpoint by validation loss.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Train PenGPT.")
    ap.add_argument("--data", default=PROCESSED)
    ap.add_argument("--out", default=CKPT)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hours", type=float, default=0, help="time budget; 0 means no limit")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--n-mix", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--val", type=int, default=20000, help="max validation drawings")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--resume", help="resume from a *.last.pt file")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t_start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    amp = dev == "cuda"

    d = torch.load(args.data, weights_only=False)
    points, lengths, labels = d["points"], d["lengths"].long(), d["labels"].long()
    n = len(points)
    perm = np.random.default_rng(1234).permutation(n)
    n_val = min(args.val, max(1, n // 20))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    points, lengths, labels = points.to(dev), lengths.to(dev), labels.to(dev)
    train_len = lengths[train_idx].cpu().numpy()
    scale = d["scale"]

    resume = torch.load(args.resume, map_location=dev, weights_only=False) if args.resume else None
    config = resume["config"] if resume else dict(
        n_classes=len(d["categories"]), emb=args.emb, hidden=args.hidden,
        n_mix=args.n_mix, layers=args.layers, dropout=args.dropout)
    model = PenGPT(**config).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best, total_epochs = 1, float("inf"), args.epochs
    if resume:
        model.load_state_dict(resume["state_dict"])
        opt.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        start_epoch, best = resume["epoch"] + 1, resume["best"]
        total_epochs = max(resume["total_epochs"], start_epoch)
        print(f"Resumed from epoch {resume['epoch']} (best val {best:.3f})")

    n_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    print(f"{len(train_idx)} train / {n_val} val drawings, {len(d['categories'])} classes, "
          f"{n_params / 1e6:.2f}M params, {steps_per_epoch} steps/epoch, device {dev}"
          f"{' (mixed precision)' if amp else ''}", flush=True)

    def lr_at(step):
        progress = min(step / max(1, total_epochs * steps_per_epoch), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

    def batch_loss(ids, aug):
        ids = torch.as_tensor(ids, device=dev)
        x, lens = stroke5_batch(points[ids], lengths[ids], scale)
        if aug:
            x = augment(x)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            y, _ = model(x[:, :-1], labels[ids])
        return loss_fn(model, y, x[:, 1:], lens)

    def validate():
        model.eval()
        tot = torch.zeros(3, device=dev)
        batches = [val_idx[i:i + 512] for i in range(0, n_val, 512)]
        with torch.no_grad():
            for b in batches:
                loss, o, p = batch_loss(b, aug=False)
                tot += torch.stack([loss, o, p]) * len(b)
        return (tot / n_val).tolist()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    last_path = os.path.splitext(args.out)[0] + ".last.pt"
    epoch = start_epoch
    while epoch <= total_epochs:
        model.train()
        t0 = time.time()
        run = torch.zeros(1, device=dev)
        step0 = (epoch - 1) * steps_per_epoch
        for i, b in enumerate(bucket_batches(train_len, args.batch, rng)):
            for g in opt.param_groups:
                g["lr"] = lr_at(step0 + i)
            loss, _, _ = batch_loss(train_idx[b], aug=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.detach()
            if (i + 1) % 2000 == 0:
                print(f"  epoch {epoch} step {i + 1}/{steps_per_epoch}  loss {run.item() / (i + 1):.3f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        v, vo, vp = validate()
        t_epoch = time.time() - t0
        print(f"epoch {epoch:2d}/{total_epochs}  train {run.item() / steps_per_epoch:.3f}  val {v:.3f}  "
              f"(offset {vo:.3f}, pen {vp:.3f})  lr {lr_at(step0 + steps_per_epoch):.2e}  {t_epoch:.0f}s",
              flush=True)

        if args.hours and epoch == start_epoch:
            left = args.hours * 3600 - (time.time() - t_start)
            fit = epoch + int(left // (t_epoch * 1.02))
            if fit < total_epochs:
                total_epochs = max(fit, epoch)
                print(f"Time budget fits {total_epochs} epochs in total; schedule adjusted.", flush=True)

        if v < best:
            best = v
            save(args.out, model, d, len(train_idx), {"val_loss": v, "epoch": epoch})
        save(last_path, model, d, len(train_idx), {
            "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "best": best, "total_epochs": total_epochs})
        if args.hours and time.time() - t_start + t_epoch * 1.02 > args.hours * 3600 and epoch < total_epochs:
            print("Stopping early to stay inside the time budget. Resume with --resume "
                  f"{last_path}", flush=True)
            break
        epoch += 1
    print(f"best val loss {best:.3f}, saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
