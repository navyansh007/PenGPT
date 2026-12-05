"""Single-stroke handwriting font built from line and arc primitives.

Each glyph lives in a 4 x 6 box with y pointing down and the baseline at y = 6.
"""
import numpy as np

from .primitives import parse, wobble

GLYPH_W, GLYPH_H, GAP, SPACE = 4.0, 6.0, 1.4, 3.0

GLYPHS = {
    "A": "L 0 6 2 0; L 2 0 4 6 | L 0.7 4 3.3 4",
    "B": "L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.5 1.5 1.5 -90 90; L 2.5 3 0 3 | L 0 3 2.5 3; A 2.5 4.5 1.5 1.5 -90 90; L 2.5 6 0 6",
    "C": "A 2 3 2 3 -40 -320",
    "D": "L 0 0 0 6 | L 0 0 1.5 0; A 1.5 3 2.5 3 -90 90; L 1.5 6 0 6",
    "E": "L 4 0 0 0; L 0 0 0 6; L 0 6 4 6 | L 0 3 3 3",
    "F": "L 4 0 0 0; L 0 0 0 6 | L 0 3 3 3",
    "G": "A 2 3 2 3 -40 -360; L 4 3 2.2 3",
    "H": "L 0 0 0 6 | L 4 0 4 6 | L 0 3 4 3",
    "I": "L 2 0 2 6 | L 1 0 3 0 | L 1 6 3 6",
    "J": "L 4 0 4 4.5; A 2 4.5 2 1.5 0 180",
    "K": "L 0 0 0 6 | L 4 0 0 3.6 | L 1.3 2.5 4 6",
    "L": "L 0 0 0 6; L 0 6 4 6",
    "M": "L 0 6 0 0; L 0 0 2 3.5; L 2 3.5 4 0; L 4 0 4 6",
    "N": "L 0 6 0 0; L 0 0 4 6; L 4 6 4 0",
    "O": "A 2 3 2 3 -90 270",
    "P": "L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.6 1.5 1.6 -90 90; L 2.5 3.2 0 3.2",
    "Q": "A 2 3 2 3 -90 270 | L 2.6 4.4 4 6.2",
    "R": "L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.6 1.5 1.6 -90 90; L 2.5 3.2 0 3.2 | L 1.8 3.2 4 6",
    "S": "A 2 1.5 2 1.5 -20 -270; A 2 4.5 2 1.5 -90 160",
    "T": "L 0 0 4 0 | L 2 0 2 6",
    "U": "L 0 0 0 4; A 2 4 2 2 180 0; L 4 4 4 0",
    "V": "L 0 0 2 6; L 2 6 4 0",
    "W": "L 0 0 1 6; L 1 6 2 2; L 2 2 3 6; L 3 6 4 0",
    "X": "L 0 0 4 6 | L 4 0 0 6",
    "Y": "L 0 0 2 3; L 2 3 4 0 | L 2 3 2 6",
    "Z": "L 0 0 4 0; L 4 0 0 6; L 0 6 4 6",
    "0": "A 2 3 2 3 -90 270 | L 3.2 0.8 0.8 5.2",
    "1": "L 1 1 2 0; L 2 0 2 6 | L 1 6 3 6",
    "2": "A 2 1.8 2 1.8 -170 30; L 3.73 2.7 0 6; L 0 6 4 6",
    "3": "A 2 1.5 2 1.5 -160 90 | A 2 4.5 2 1.5 -90 160",
    "4": "L 3 6 3 0; L 3 0 0 4; L 0 4 4 4",
    "5": "L 4 0 0.3 0; L 0.3 0 0.2 3; A 2 4.3 2 1.7 -140 150",
    "6": "L 3.5 0 0.4 3.6 | A 2 4.3 2 1.7 0 360",
    "7": "L 0 0 4 0; L 4 0 1.5 6",
    "8": "A 2 1.5 1.7 1.5 90 450 | A 2 4.5 2 1.5 -90 270",
    "9": "A 2 1.7 2 1.7 0 360 | L 4 1.7 3.4 6",
    ".": "A 2 5.8 0.2 0.2 0 360",
    ",": "L 2.2 5.6 1.6 6.8",
    "!": "L 2 0 2 4.3 | A 2 5.8 0.2 0.2 0 360",
    "?": "A 2 1.5 2 1.5 -160 90; L 2 3 2 4.3 | A 2 5.8 0.2 0.2 0 360",
    "-": "L 1 3 3 3",
    "+": "L 0.5 3 3.5 3 | L 2 1.5 2 4.5",
    "'": "L 2 0 2 1.5",
    ":": "A 2 2 0.2 0.2 0 360 | A 2 5.8 0.2 0.2 0 360",
    "/": "L 4 0 0 6",
    "&": "L 4 6 0.6 1.8; A 1.8 1.4 1.2 1.2 150 -30; L 2.8 2.2 0 5; A 1.5 4.8 1.5 1.2 180 60; L 2.2 5.8 4 3.4",
    "<": "L 4 0.5 0 3; L 0 3 4 5.5",
    ">": "L 0 0.5 4 3; L 4 3 0 5.5",
}

PARSED = {ch: parse(spec) for ch, spec in GLYPHS.items()}


def supported(ch):
    """Tells whether a character can be written.

    Args:
        ch: A single character.

    Returns:
        True if the character has a glyph or is a space.
    """
    return ch == " " or ch.upper() in PARSED


def text_strokes(text, rng=None, wobble_amount=0.12, slant=0.12):
    """Writes a line of text as hand-drawn strokes.

    Unsupported characters are skipped. Each letter gets its own small random
    tilt, size and baseline shift so the writing does not look typeset.

    Args:
        text: Text to write.
        rng: Optional ``numpy.random.Generator``.
        wobble_amount: Hand tremor in glyph units.
        slant: Italic shear factor.

    Returns:
        List of (N, 2) strokes in glyph units, about 6 units tall.
    """
    rng = rng or np.random.default_rng()
    strokes, x = [], 0.0
    for ch in text:
        if ch == " ":
            x += SPACE
            continue
        glyph = PARSED.get(ch.upper())
        if glyph is None:
            continue
        s = rng.uniform(0.92, 1.06)
        rot = np.radians(rng.normal(0, 2.5))
        c, sn = np.cos(rot), np.sin(rot)
        dy = rng.normal(0, 0.12)
        for st in glyph:
            p = st - [GLYPH_W / 2, GLYPH_H]
            p = p @ np.array([[c, sn], [-sn, c]]) * s
            p[:, 0] -= p[:, 1] * slant
            p += [x + GLYPH_W / 2, GLYPH_H + dy]
            strokes.append(wobble(p, wobble_amount, rng))
        x += GLYPH_W + GAP
    return strokes
