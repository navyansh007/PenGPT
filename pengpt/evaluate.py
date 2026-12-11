"""Measures how recognizable generated drawings are.

For every category, several drawings are generated and classified by the
sketch classifier. Two numbers are reported:

* **single**: how often one drawing is recognized as its category. This is the
  honest measure of the generator.
* **best-of-N**: how often the drawing picked by the classifier out of N
  attempts is recognized. The same classifier picks and judges, so this
  number is optimistic; it shows what the app delivers, not model quality.

Example:
    $ python -m pengpt.evaluate --per-class 24 --best-of 8
"""
import argparse
import json
import time

import numpy as np
import torch

from .classifier import CLASSIFIER, classify, load_classifier
from .model import load, sample_batch
from .train import CKPT, default_device


def evaluate(model, ckpt, clf, clf_categories, per_class=24, best_of=8, temperature=0.25,
             classes_per_batch=32, seed=0, log=print):
    """Generates and classifies drawings for every category.

    Args:
        model: Trained generator.
        ckpt: Generator checkpoint dictionary.
        clf: Trained :class:`pengpt.classifier.SketchClassifier`.
        clf_categories: Category names in the classifier's output order.
        per_class: Drawings per category; a multiple of ``best_of``.
        best_of: Group size for the best-of-N measure.
        temperature: Sampling temperature.
        classes_per_batch: Categories sampled together in one batch.
        seed: Random seed.
        log: Function used for progress messages.

    Returns:
        Report dictionary with overall and per-category results.
    """
    cats = ckpt["categories"]
    clf_index = {c: i for i, c in enumerate(clf_categories)}
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for start in range(0, len(cats), classes_per_batch):
        group = list(range(start, min(start + classes_per_batch, len(cats))))
        cls = [c for c in group for _ in range(per_class)]
        drawings = sample_batch(model, cls, len(cls), ckpt["scale"], temperature, ckpt["max_len"], rng)
        probs = classify(clf, drawings)
        for j, c in enumerate(group):
            p = probs[j * per_class:(j + 1) * per_class]
            target = clf_index[cats[c]]
            top = np.argsort(-p, 1)[:, :3]
            single = float((top[:, 0] == target).mean())
            single3 = float((top == target).any(1).mean())
            n_groups = per_class // best_of
            picks = [k * best_of + int(np.argmax(p[k * best_of:(k + 1) * best_of, target]))
                     for k in range(n_groups)]
            best = float(np.mean([top[i, 0] == target for i in picks])) if picks else float("nan")
            rows.append({"category": cats[c], "single_top1": single, "single_top3": single3,
                         f"best_of_{best_of}_top1": best})
        log(f"  {min(start + classes_per_batch, len(cats))}/{len(cats)} categories  "
            f"{time.time() - t0:.0f}s")
    key = f"best_of_{best_of}_top1"
    overall = {k: float(np.nanmean([r[k] for r in rows])) for k in ("single_top1", "single_top3", key)}
    rows.sort(key=lambda r: r["single_top1"])
    return {"overall": overall, "per_category": rows, "temperature": temperature,
            "per_class": per_class, "best_of": best_of}


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Evaluate PenGPT drawings with the sketch classifier.")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--classifier", default=CLASSIFIER)
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--best-of", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--classes-per-batch", type=int, default=32)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", help="write the full report as JSON")
    args = ap.parse_args(argv)

    model, ckpt = load(args.ckpt, args.device)
    clf, cck = load_classifier(args.classifier, args.device)
    missing = set(ckpt["categories"]) - set(cck["categories"])
    if missing:
        raise SystemExit(f"Classifier does not know: {sorted(missing)[:10]}")
    print(f"Classifier accuracy on real sketches: top-1 {cck['val_top1']:.1%}, "
          f"top-3 {cck['val_top3']:.1%} (upper bound for generated drawings)", flush=True)
    with torch.no_grad():
        report = evaluate(model, ckpt, clf, cck["categories"], args.per_class, args.best_of, args.temperature,
                          args.classes_per_batch, log=lambda m: print(m, flush=True))
    report["classifier_real_top1"] = cck["val_top1"]
    o = report["overall"]
    key = f"best_of_{args.best_of}_top1"
    print(f"\nGenerated drawings recognized (top-1): single {o['single_top1']:.1%}, "
          f"top-3 {o['single_top3']:.1%}, best-of-{args.best_of} {o[key]:.1%}")
    rows = report["per_category"]
    print("\nHardest:", ", ".join(f"{r['category']} {r['single_top1']:.0%}" for r in rows[:10]))
    print("Easiest:", ", ".join(f"{r['category']} {r['single_top1']:.0%}" for r in rows[-10:]))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"Report -> {args.out}")


if __name__ == "__main__":
    main()
