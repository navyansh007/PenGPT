"""Command-line chatbot for PenGPT.

Example:
    $ python -m pengpt.chat
    you> draw two cats and write "meow"
"""
import argparse
import os
import sys

import numpy as np

from .canvas import Canvas, Item
from .classifier import CLASSIFIER, classify, load_classifier
from .data import ROOT
from .font import supported, text_strokes
from .model import load, sample_batch
from .parser import parse

CKPT = os.path.join(ROOT, "checkpoints", "pengpt.pt")
OUT_DIR = os.path.join(ROOT, "outputs")

HELP = """Ask in plain English, for example:
  draw a cat and a house
  draw three small stars and a big sun
  write "hello world"
  add a tree                (keeps the current drawing)
Commands:
  /list           things I can draw
  /undo           remove the last thing added
  /clear          start a new drawing
  /save [file]    save the drawing as PNG
  /temp [0.1-1]   show or set creativity (default 0.25)
  /seed N         make results repeatable
  /help, /quit"""


def scribble_score(strokes, grid=6):
    """Measures how much of a drawing is bunched into one small area.

    The pen path is resampled at even spacing and dropped into a grid over
    the drawing's bounding box. The score is the share of the path that
    falls in the busiest cell, so tangled scribbles score high and clean
    outlines score low.

    Args:
        strokes: List of (N, 2) arrays.
        grid: Number of grid cells along the longer side.

    Returns:
        Score between 0 and 1, or infinity for an empty or tiny drawing.
    """
    strokes = [s for s in strokes if len(s) >= 2]
    if not strokes:
        return float("inf")
    pts = np.concatenate(strokes)
    size = np.ptp(pts, 0).max()
    if size < 20:
        return float("inf")
    step = size / 60
    even = []
    for s in strokes:
        dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(s, axis=0).T))])
        t = np.arange(0, dist[-1] + step, step)
        even.append(np.stack([np.interp(t, dist, s[:, 0]), np.interp(t, dist, s[:, 1])], 1))
    even = np.concatenate(even)
    cells = np.minimum(((even - pts.min(0)) / size * grid).astype(int), grid - 1)
    _, counts = np.unique(cells, axis=0, return_counts=True)
    return counts.max() / len(even)


class PenGPT:
    """Turns parsed requests into canvas items with the trained model.

    Args:
        ckpt_path: Path to the trained checkpoint.
        temperature: Sampling temperature.
        seed: Optional random seed.
        device: Torch device for inference.
    """

    def __init__(self, ckpt_path=CKPT, temperature=0.25, seed=None, device="cpu",
                 classifier_path=CLASSIFIER):
        self.model, ckpt = load(ckpt_path, device)
        self.categories = ckpt["categories"]
        self.scale = ckpt["scale"]
        self.max_len = ckpt["max_len"]
        self.n_train = ckpt.get("n_train")
        self.per_class = ckpt.get("per_class")
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.classifier, self.clf_index = None, {}
        if classifier_path and os.path.exists(classifier_path):
            clf, cck = load_classifier(classifier_path, device)
            if set(self.categories) <= set(cck["categories"]):
                self.classifier = clf
                self.clf_index = {c: i for i, c in enumerate(cck["categories"])}

    def draw(self, category, tries=8):
        """Draws several attempts at once and keeps the best one.

        With a classifier, the attempt it most confidently recognizes as the
        category wins. Without one, the least scribbly attempt wins. Attempts
        that never finish before the length limit are ranked last, since they
        are usually the model looping.

        Args:
            category: Category name to draw.
            tries: Number of attempts.

        Returns:
            List of (N, 2) strokes.
        """
        idx = self.categories.index(category)
        drawings = sample_batch(self.model, idx, tries, self.scale, self.temperature,
                                self.max_len, self.rng)
        scores = np.array([scribble_score(d) for d in drawings])
        if self.classifier is not None:
            probs = classify(self.classifier, drawings)[:, self.clf_index[category]]
            scores = -probs + 0.5 * np.maximum(scores - 0.2, 0)
        runaway = np.array([sum(len(s) for s in d) >= self.max_len for d in drawings])
        scores = np.where(runaway, scores + 1.0, scores)
        scores = np.where(np.isfinite(scores), scores, 1e9)
        return drawings[int(np.argmin(scores))]

    def items_for(self, requests):
        """Creates canvas items for parsed requests.

        Args:
            requests: List of :class:`pengpt.parser.Request`.

        Returns:
            List of :class:`pengpt.canvas.Item`.
        """
        items = []
        for r in requests:
            if r.kind == "text":
                items.append(Item("text", r.value, text_strokes(r.value, self.rng), r.size))
            else:
                for _ in range(r.count):
                    items.append(Item("sketch", r.value, self.draw(r.value), r.size))
        return items


def describe(requests):
    """Writes a short reply describing what was drawn.

    Args:
        requests: List of :class:`pengpt.parser.Request`.

    Returns:
        A human-readable sentence.
    """
    parts = []
    for r in requests:
        if r.kind == "text":
            parts.append(f'the words "{r.value}"')
        elif r.value.lower().startswith("the "):
            parts.append(("the " + r.value[4:]) if r.count == 1 else f"{r.count} × {r.value[4:]}")
        elif r.count == 1:
            parts.append(("an " if r.value[0].lower() in "aeiou" else "a ") + r.value)
        else:
            plural = r.value + ("es" if r.value.endswith(("sh", "ch", "x", "s")) else "s")
            parts.append(f"{r.count} {plural}")
    if len(parts) > 1:
        parts = [", ".join(parts[:-1]) + " and " + parts[-1]]
    return f"Here you go: {parts[0]}."


class Session:
    """Holds one conversation: the canvas, its history and output files.

    Args:
        engine: A :class:`PenGPT` instance.
        out_dir: Directory for saved PNG files.
        preview: Whether to print a braille preview in replies.
        autosave: Whether to save a PNG after every change.
    """

    def __init__(self, engine, out_dir=OUT_DIR, preview=True, autosave=True):
        self.engine = engine
        self.autosave = autosave
        self.canvas = Canvas()
        self.history = []
        self.out_dir = out_dir
        self.preview = preview
        self.turn = 0

    def save(self, path=None):
        """Saves the canvas as a PNG.

        Args:
            path: Output path. Numbered automatically when omitted.

        Returns:
            The path written.
        """
        os.makedirs(self.out_dir, exist_ok=True)
        if path is None:
            self.turn += 1
            path = os.path.join(self.out_dir, f"drawing_{self.turn:03d}.png")
        self.canvas.render(path)
        return path

    def show(self, reply):
        """Appends the preview and saved file path to a reply.

        Args:
            reply: Text reply.

        Returns:
            Full reply string.
        """
        body = "\n" + self.canvas.preview() if self.preview else ""
        if not self.autosave:
            return reply + body
        path = self.save()
        return f"{reply}{body}\n(saved to {os.path.relpath(path)})"

    def handle(self, message):
        """Processes one user message.

        Args:
            message: Raw user input.

        Returns:
            Tuple ``(reply, keep_running)``.
        """
        msg = message.strip()
        if not msg:
            return "", True
        if msg.startswith("/"):
            return self.command(msg)
        low = msg.lower().strip(" .!")
        if low in ("quit", "exit", "bye", "goodbye"):
            return "Bye! Happy drawing.", False
        if low in ("hi", "hello", "hey", "hii", "yo", "good morning", "good evening"):
            return "Hello! What should I draw? For example: draw a cat under the sun.", True
        if low in ("thanks", "thank you", "thx", "nice", "cool", "great"):
            return "Glad you like it! Want me to draw something else?", True
        if low in ("help", "what can you do", "what can you draw"):
            return HELP, True
        if low in ("clear", "start over", "reset", "new"):
            return self.command("/clear")
        if low in ("undo", "remove that", "remove last"):
            return self.command("/undo")

        parsed = parse(msg, self.engine.categories)
        bad = [r for r in parsed.items if r.kind == "text" and not any(supported(c) for c in r.value)]
        parsed.items = [r for r in parsed.items if r not in bad]
        if not parsed.items:
            if parsed.unknown:
                return (f"Sorry, I can't draw {', '.join(parsed.unknown)} yet. "
                        "Type /list to see what I can draw."), True
            return "I didn't catch what to draw. Try: draw a cat and a tree. Type /help for more.", True
        only_text = all(r.kind == "text" for r in parsed.items)
        if not parsed.append and not (only_text and self.canvas.items):
            self.canvas = Canvas()
            self.history = []
        new = self.engine.items_for(parsed.items)
        self.canvas.items += new
        self.history.append(len(new))
        return self.show(describe(parsed.items)), True

    def command(self, msg):
        """Runs a slash command.

        Args:
            msg: Command text starting with ``/``.

        Returns:
            Tuple ``(reply, keep_running)``.
        """
        name, _, arg = msg[1:].partition(" ")
        arg = arg.strip()
        if name in ("quit", "exit", "q"):
            return "Bye! Happy drawing.", False
        if name == "help":
            return HELP, True
        if name == "list":
            return "I can draw: " + ", ".join(self.engine.categories) + ".\nI can also write text.", True
        if name == "clear":
            self.canvas, self.history = Canvas(), []
            return "Canvas cleared.", True
        if name == "undo":
            if not self.history:
                return "Nothing to undo.", True
            n = self.history.pop()
            self.canvas.items = self.canvas.items[:-n]
            if not self.canvas.items:
                return "Removed it. The canvas is empty now.", True
            return self.show("Removed the last addition."), True
        if name == "save":
            if not self.canvas.items:
                return "Nothing to save yet.", True
            path = arg or None
            if path and not path.lower().endswith(".png"):
                path += ".png"
            if path and not os.path.dirname(path):
                path = os.path.join(self.out_dir, path)
            return f"Saved to {self.save(path)}", True
        if name == "temp":
            if not arg:
                return f"Temperature is {self.engine.temperature}.", True
            try:
                t = float(arg)
            except ValueError:
                return "Usage: /temp 0.25", True
            self.engine.temperature = min(max(t, 0.05), 1.5)
            return f"Temperature set to {self.engine.temperature}.", True
        if name == "seed":
            try:
                self.engine.rng = np.random.default_rng(int(arg))
            except ValueError:
                return "Usage: /seed 42", True
            return f"Seed set to {arg}.", True
        return f"Unknown command /{name}. Type /help.", True


def main(argv=None):
    """Runs the interactive chat, or answers one message with ``--once``.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Chat with PenGPT.")
    ap.add_argument("--once", help="answer a single message and exit")
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)

    if not os.path.exists(args.ckpt):
        sys.exit(f"No model at {args.ckpt}. Run: python -m pengpt.data && python -m pengpt.train")
    session = Session(PenGPT(args.ckpt, args.temp, args.seed), args.out, not args.no_preview)

    if args.once:
        print(session.handle(args.once)[0])
        return
    print("PenGPT: Hi! I draw with a pen. Tell me what to draw, or type /help.")
    while True:
        try:
            msg = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("\nPenGPT: Bye! Happy drawing.")
            break
        reply, running = session.handle(msg)
        if reply:
            print("PenGPT: " + reply)
        if not running:
            break


if __name__ == "__main__":
    main()
