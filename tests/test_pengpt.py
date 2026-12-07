"""Unit tests for PenGPT. Run with ``python -m unittest``."""
import os
import tempfile
import unittest

import numpy as np
import torch

from pengpt.canvas import Canvas, Item
from pengpt.chat import PenGPT, Session, describe, scribble_score
from pengpt.data import CATEGORIES, drawing_to_stroke3, to_stroke5
from pengpt.font import GLYPHS, supported, text_strokes
from pengpt.model import PenGPT as Model
from pengpt.model import loss_fn, sample, stroke3_to_strokes
from pengpt.parser import Request, parse
from pengpt.primitives import arc, line, parse as parse_spec, wobble


class TestData(unittest.TestCase):
    """Tests for stroke format conversion."""

    def test_stroke3_roundtrip(self):
        """Converting to stroke-3 and back recovers the strokes up to translation."""
        drawing = [[[10, 20, 30], [5, 5, 40]], [[50, 60], [70, 80]]]
        s3 = drawing_to_stroke3(drawing)
        self.assertEqual(s3.shape, (5, 3))
        self.assertEqual(list(s3[:, 2]), [0, 0, 1, 0, 1])
        strokes = stroke3_to_strokes(s3)
        self.assertEqual(len(strokes), 2)
        np.testing.assert_allclose(strokes[1][-1] - strokes[0][0], [50, 75])

    def test_stroke5_padding(self):
        """Padding adds a start token and end-of-drawing rows."""
        x, lengths = to_stroke5([np.array([[1, 2, 0], [3, 4, 1]], np.float32)], 4)
        self.assertEqual(tuple(x.shape), (1, 5, 5))
        self.assertEqual(lengths.item(), 2)
        self.assertEqual(x[0, 0, 2].item(), 1)
        self.assertEqual(x[0, 2, 3].item(), 1)
        self.assertEqual(x[0, 3:, 4].sum().item(), 2)


class TestModel(unittest.TestCase):
    """Tests for the network, loss and sampler."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(3, emb=8, hidden=16, n_mix=2)

    def test_forward_and_loss(self):
        """The loss is finite and backpropagates."""
        x, lengths = to_stroke5([np.random.randn(6, 3).astype(np.float32).clip(0, 1)] * 2, 8)
        y, _ = self.model(x[:, :-1], torch.tensor([0, 2]))
        self.assertEqual(tuple(y.shape), (2, 8, 6 * 2 + 3))
        loss, _, _ = loss_fn(self.model, y, x[:, 1:], lengths)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_sample(self):
        """Sampling returns a list of 2D point arrays."""
        strokes = sample(self.model, 1, 30.0, max_len=20, rng=np.random.default_rng(0))
        for s in strokes:
            self.assertEqual(s.shape[1], 2)


class TestPrimitives(unittest.TestCase):
    """Tests for pen primitives and the handwriting font."""

    def test_line_and_arc_endpoints(self):
        """Primitives start and end where requested."""
        np.testing.assert_allclose(line(0, 0, 4, 2)[[0, -1]], [[0, 0], [4, 2]])
        np.testing.assert_allclose(arc(0, 0, 1, 1, 0, 90)[[0, -1]], [[1, 0], [0, 1]], atol=1e-9)

    def test_wobble_keeps_endpoints(self):
        """Hand wobble keeps a stroke's endpoints in place."""
        p = line(0, 0, 10, 0)
        w = wobble(p, 0.5, np.random.default_rng(0))
        np.testing.assert_allclose(w[[0, -1]], p[[0, -1]], atol=1e-9)

    def test_spec_parsing(self):
        """Strokes are split on | and joined on ;."""
        self.assertEqual(len(parse_spec("L 0 0 1 1; L 1 1 2 0 | A 0 0 1 1 0 360")), 2)

    def test_every_glyph_parses(self):
        """Every glyph produces at least one stroke."""
        for ch in GLYPHS:
            self.assertTrue(text_strokes(ch, np.random.default_rng(0)), ch)

    def test_text_skips_unsupported(self):
        """Unsupported characters are ignored and lowercase is accepted."""
        self.assertTrue(supported("a"))
        self.assertFalse(supported("@"))
        self.assertEqual(len(text_strokes("@@", np.random.default_rng(0))), 0)


class TestParser(unittest.TestCase):
    """Tests for message parsing."""

    def kinds(self, msg):
        return [(r.kind, r.value, r.count) for r in parse(msg, CATEGORIES).items]

    def test_counts_and_plurals(self):
        self.assertEqual(self.kinds("draw two cats and 3 butterflies"),
                         [("sketch", "cat", 2), ("sketch", "butterfly", 3)])

    def test_multiword_and_alias(self):
        self.assertEqual(self.kinds("a smiley face on a plane"),
                         [("sketch", "smiley face", 1), ("sketch", "airplane", 1)])

    def test_quoted_and_unquoted_text(self):
        self.assertEqual(self.kinds('draw a tree and write "Hi there"'),
                         [("sketch", "tree", 1), ("text", "Hi there", 1)])
        self.assertEqual(self.kinds("write happy birthday"), [("text", "happy birthday", 1)])

    def test_sizes(self):
        items = parse("a tiny star and a huge sun", CATEGORIES).items
        self.assertLess(items[0].size, 1)
        self.assertGreater(items[1].size, 1)

    def test_typo_and_prepositions(self):
        self.assertEqual(self.kinds("a huose under the sun"),
                         [("sketch", "house", 1), ("sketch", "sun", 1)])

    def test_shape_suffix(self):
        self.assertEqual(self.kinds("a zigzag line"), [("sketch", "zigzag", 1)])

    def test_append_and_unknown(self):
        self.assertTrue(parse("add a moon", CATEGORIES).append)
        p = parse("draw a dragon", CATEGORIES)
        self.assertEqual((p.items, p.unknown), ([], ["dragon"]))


class TestCanvasAndChat(unittest.TestCase):
    """Tests for rendering and the chat session using a tiny untrained model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        model = Model(len(CATEGORIES), emb=8, hidden=16, n_mix=2)
        cls.ckpt = os.path.join(cls.tmp.name, "m.pt")
        torch.save({"config": model.config, "state_dict": model.state_dict(),
                    "categories": CATEGORIES, "scale": 30.0, "max_len": 30}, cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_canvas_render_and_preview(self):
        c = Canvas([Item("sketch", "x", [line(0, 0, 10, 10)]), Item("text", "hi", text_strokes("hi"))])
        img = c.render()
        self.assertGreater(img.size[0], 100)
        self.assertTrue(c.preview().strip())

    def test_scribble_score(self):
        """Tangled scribbles score higher than clean outlines."""
        rng = np.random.default_rng(0)
        clean = [arc(100, 100, 80, 80, 0, 360)]
        tangle = [np.concatenate([clean[0], 30 + rng.normal(0, 3, (200, 2)).cumsum(0) * 0.3])]
        self.assertLess(scribble_score(clean), 0.15)
        self.assertGreater(scribble_score(tangle), scribble_score(clean))
        self.assertEqual(scribble_score([]), float("inf"))

    def test_describe(self):
        self.assertEqual(describe([Request("sketch", "apple"), Request("sketch", "cat", 2),
                                   Request("text", "yo")]),
                         'Here you go: an apple, 2 cats and the words "yo".')

    def test_session_flow(self):
        s = Session(PenGPT(self.ckpt, seed=0), self.tmp.name, preview=False)
        reply, running = s.handle("draw two cats")
        self.assertTrue(running)
        self.assertIn("2 cats", reply)
        self.assertEqual(len(s.canvas.items), 2)
        s.handle("add a sun")
        self.assertEqual(len(s.canvas.items), 3)
        s.handle("/undo")
        self.assertEqual(len(s.canvas.items), 2)
        s.handle("draw a moon")
        self.assertEqual(len(s.canvas.items), 1)
        s.handle('write "night"')
        self.assertEqual([it.kind for it in s.canvas.items], ["sketch", "text"])
        self.assertIn("Hello", s.handle("hi")[0])
        self.assertIn("can't draw", s.handle("draw a dragon")[0])
        self.assertTrue(os.path.exists(s.handle("/save x")[0].split("Saved to ")[1]))
        self.assertFalse(s.handle("/quit")[1])


if __name__ == "__main__":
    unittest.main()
