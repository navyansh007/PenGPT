"""Canvas layout and rendering to PNG and to the terminal.

A canvas holds a list of items. Each item is a set of strokes that is fitted
into a box: drawings are laid out in rows and lines of text go below them.
"""
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

CELL = 220
TEXT_H = 70
PAD = 24
PER_ROW = 4


@dataclass
class Item:
    """One thing on the canvas.

    Attributes:
        kind: ``"sketch"`` or ``"text"``.
        label: Category name or the written text.
        strokes: List of (N, 2) point arrays in any units.
        size: Relative size multiplier, 1.0 is normal.
    """

    kind: str
    label: str
    strokes: list
    size: float = 1.0


@dataclass
class Canvas:
    """Ordered collection of items that can be laid out and rendered.

    Attributes:
        items: Items in the order they were added.
    """

    items: list = field(default_factory=list)

    def layout(self):
        """Places every item and returns strokes in pixel coordinates.

        Returns:
            Tuple ``(strokes, width, height)``.
        """
        groups, width, height = self.layout_items()
        return [s for g in groups for s in g], width, height

    def layout_items(self):
        """Places every item and returns its strokes in pixel coordinates.

        Returns:
            Tuple ``(groups, width, height)`` where ``groups[i]`` holds the
            strokes of ``items[i]``.
        """
        sketches = [it for it in self.items if it.kind == "sketch"]
        texts = [it for it in self.items if it.kind == "text"]
        rows = [sketches[i:i + PER_ROW] for i in range(0, len(sketches), PER_ROW)]
        row_w = [sum(CELL * it.size for it in r) for r in rows]
        text_w = [_text_width(it) for it in texts]
        width = int(max(row_w + text_w + [CELL]) + 2 * PAD)
        placed, y = {}, PAD
        for r, w in zip(rows, row_w):
            h = max(CELL * it.size for it in r)
            x = (width - w) / 2
            for it in r:
                box = CELL * it.size
                placed[id(it)] = _fit(it.strokes, x + 8, y + (h - box) / 2 + 8, box - 16, box - 16)
                x += box
            y += h
        for it, w in zip(texts, text_w):
            th = TEXT_H * it.size
            placed[id(it)] = _fit(it.strokes, (width - w) / 2, y + 8, w, th - 16)
            y += th
        return [placed[id(it)] for it in self.items], width, int(y + PAD)

    def render(self, path=None, line_width=3):
        """Draws the canvas as a black-on-white image.

        Args:
            path: Optional PNG path to save to.
            line_width: Pen width in pixels.

        Returns:
            The ``PIL.Image.Image``.
        """
        strokes, w, h = self.layout()
        img = Image.new("L", (w, h), 255)
        d = ImageDraw.Draw(img)
        for s in strokes:
            pts = [tuple(p) for p in s]
            if len(pts) == 1:
                x, y = pts[0]
                d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=0)
            else:
                d.line(pts, fill=0, width=line_width, joint="curve")
        if path:
            img.save(path)
        return img

    def preview(self, cols=80):
        """Renders the canvas as braille characters for the terminal.

        Args:
            cols: Maximum width in characters.

        Returns:
            Multi-line string.
        """
        strokes, w, h = self.layout()
        if not strokes:
            return ""
        cols = min(cols, max(20, w // 8))
        k = cols * 2 / w
        pw, ph = cols * 2, int(np.ceil(h * k / 4)) * 4
        img = Image.new("1", (pw, ph), 0)
        d = ImageDraw.Draw(img)
        for s in strokes:
            pts = [tuple(p * k) for p in s]
            if len(pts) == 1:
                d.point(pts, fill=1)
            else:
                d.line(pts, fill=1, width=1)
        px = np.array(img, dtype=np.uint8)
        dots = [(0, 0, 0x01), (1, 0, 0x02), (2, 0, 0x04), (0, 1, 0x08),
                (1, 1, 0x10), (2, 1, 0x20), (3, 0, 0x40), (3, 1, 0x80)]
        lines = []
        for r in range(0, ph, 4):
            row = ""
            for c in range(0, pw, 2):
                code = sum(bit for dy, dx, bit in dots if px[r + dy, c + dx])
                row += chr(0x2800 + code)
            lines.append(row.rstrip("⠀"))
        return "\n".join(lines)


def _text_width(item):
    """Pixel width a text item needs at its height.

    Args:
        item: A text :class:`Item`.

    Returns:
        Width in pixels.
    """
    if not item.strokes:
        return 0.0
    pts = np.concatenate(item.strokes)
    w, h = np.ptp(pts[:, 0]), max(np.ptp(pts[:, 1]), 1e-6)
    return w / h * (TEXT_H * item.size - 16)


def _fit(strokes, x, y, w, h):
    """Scales and centers strokes into a box, keeping their aspect ratio.

    Args:
        strokes: List of (N, 2) arrays.
        x: Box left.
        y: Box top.
        w: Box width.
        h: Box height.

    Returns:
        List of transformed (N, 2) arrays.
    """
    if not strokes:
        return []
    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-6)
    s = min(w / span[0], h / span[1])
    off = np.array([x + (w - span[0] * s) / 2, y + (h - span[1] * s) / 2])
    return [(st - lo) * s + off for st in strokes]
