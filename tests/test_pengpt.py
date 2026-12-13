"""Unit tests for PenGPT. Run with ``python -m unittest``."""
import os
import tempfile
import unittest

import numpy as np
import torch

from pengpt.canvas import Canvas, Item
from pengpt.chat import PenGPT, Session, describe, scribble_score
from pengpt.classifier import SketchClassifier, classify, rasterize
from pengpt.data import CATEGORIES, drawing_to_points, points_to_strokes, stroke5_batch
from pengpt.evaluate import evaluate
from pengpt.font import GLYPHS, supported, text_strokes
from pengpt.model import PenGPT as Model
from pengpt.model import loss_fn, sample, sample_batch, stroke3_to_strokes
from pengpt.parser import Request, normalize, parse
from pengpt.primitives import arc, line, parse as parse_spec, wobble
from pengpt.train import bucket_batches


def tiny_dataset(path, categories, n_per_class=6, seed=0):
    """Writes a small random dataset in the compact format.

    Args:
        path: Output ``.pt`` path.
        categories: Category names.
        n_per_class: Drawings per category.
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    n = len(categories) * n_per_class
    points = np.zeros((n, 20, 3), dtype=np.uint8)
    lengths = rng.integers(3, 20, n).astype(np.int16)
    for i, L in enumerate(lengths):
        points[i, :L, :2] = rng.integers(0, 256, (L, 2))
        points[i, :L, 2] = rng.random(L) < 0.2
        points[i, L - 1, 2] = 1
    labels = np.repeat(np.arange(len(categories)), n_per_class).astype(np.int16)
    torch.save({"points": torch.from_numpy(points), "lengths": torch.from_numpy(lengths),
                "labels": torch.from_numpy(labels), "categories": list(categories),
                "scale": 40.0, "max_len": 20, "per_class": n_per_class}, path)


class TestData(unittest.TestCase):
    """Tests for the compact data format."""

    def test_points_roundtrip(self):
        """Drawings survive conversion to points and back to strokes."""
        drawing = [[[10, 20, 30], [5, 5, 40]], [[50, 60], [70, 80]]]
        p = drawing_to_points(drawing)
        self.assertEqual(p.dtype, np.uint8)
        self.assertEqual(list(p[:, 2]), [0, 0, 1, 0, 1])
        strokes = points_to_strokes(p)
        self.assertEqual(len(strokes), 2)
        np.testing.assert_allclose(strokes[1][-1], [60, 80])

    def test_stroke5_batch(self):
        """Batches start with a start token, hold offsets and end with end tokens."""
        pts = torch.zeros(2, 6, 3, dtype=torch.uint8)
        pts[0, :3] = torch.tensor([[10, 10, 0], [20, 10, 0], [20, 30, 1]], dtype=torch.uint8)
        pts[1, :2] = torch.tensor([[0, 0, 0], [5, 5, 1]], dtype=torch.uint8)
        x, lengths = stroke5_batch(pts, torch.tensor([3, 2]), 10.0)
        self.assertEqual(tuple(x.shape), (2, 5, 5))
        self.assertEqual(x[0, 0, 2].item(), 1)
        np.testing.assert_allclose(x[0, 1:4, :2].numpy(), [[0, 0], [1, 0], [0, 2]])
        self.assertEqual(x[0, 3, 3].item(), 1)
        self.assertEqual(x[0, 4, 4].item(), 1)
        np.testing.assert_allclose(x[1, 3:, 4].numpy(), [1, 1])
        np.testing.assert_allclose(x[1, 3:, :2].numpy(), 0)

    def test_bucket_batches_cover_everything(self):
        """Length bucketing returns every index exactly once."""
        lengths = np.random.default_rng(0).integers(2, 100, 1000)
        batches = bucket_batches(lengths, 64, np.random.default_rng(1))
        self.assertEqual(sorted(np.concatenate(batches).tolist()), list(range(1000)))


class TestModel(unittest.TestCase):
    """Tests for the network, loss and sampler."""

    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(3, emb=8, hidden=16, n_mix=2)

    def test_forward_and_loss(self):
        """The loss is finite and backpropagates, also with stacked layers."""
        pts = torch.randint(0, 255, (2, 8, 3), dtype=torch.uint8)
        pts[..., 2] = pts[..., 2] % 2
        x, lengths = stroke5_batch(pts, torch.tensor([8, 5]), 30.0)
        for model in (self.model, Model(3, emb=8, hidden=16, n_mix=2, layers=2, dropout=0.1)):
            y, _ = model(x[:, :-1], torch.tensor([0, 2]))
            self.assertEqual(tuple(y.shape), (2, 9, 6 * 2 + 3))
            loss, _, _ = loss_fn(model, y, x[:, 1:], lengths)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_sample(self):
        """Sampling returns lists of 2D point arrays, singly and in batches."""
        rng = np.random.default_rng(0)
        for s in sample(self.model, 1, 30.0, max_len=20, rng=rng):
            self.assertEqual(s.shape[1], 2)
        batch = sample_batch(self.model, [0, 1, 2], 3, 30.0, max_len=20, rng=rng)
        self.assertEqual(len(batch), 3)

    def test_stroke3_to_strokes(self):
        """Offsets are accumulated and split at pen lifts."""
        s3 = np.array([[0, 0, 0], [1, 0, 1], [0, 2, 0], [1, 0, 1]], dtype=float)
        strokes = stroke3_to_strokes(s3)
        self.assertEqual(len(strokes), 2)
        np.testing.assert_allclose(strokes[1][-1], [2, 2])


class TestClassifier(unittest.TestCase):
    """Tests for rasterization and the sketch classifier."""

    def test_rasterize_fits_drawing(self):
        """Any drawing is scaled into the image with ink on it."""
        img = rasterize([line(0, 0, 1000, 500)])
        self.assertEqual(img.shape, (64, 64))
        self.assertGreater(img.max(), 0)
        self.assertEqual(rasterize([]).max(), 0)

    def test_classify_shapes(self):
        """Probabilities have one row per drawing and sum to one."""
        clf = SketchClassifier(5, width=4)
        probs = classify(clf, [[line(0, 0, 1, 1)], [arc(0, 0, 1, 1, 0, 360)]])
        self.assertEqual(probs.shape, (2, 5))
        np.testing.assert_allclose(probs.sum(1), 1, rtol=1e-5)

    def test_evaluate_report(self):
        """The evaluation report covers every category."""
        cats = ["a", "b", "c"]
        model = Model(3, emb=4, hidden=8, n_mix=2)
        ckpt = {"categories": cats, "scale": 20.0, "max_len": 15}
        report = evaluate(model, ckpt, SketchClassifier(3, width=4), cats, per_class=4, best_of=2,
                          log=lambda m: None)
        self.assertEqual(len(report["per_category"]), 3)
        self.assertIn("best_of_2_top1", report["overall"])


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

    def test_full_category_names(self):
        cats = ["The Eiffel Tower", "teddy-bear", "hot air balloon", "t-shirt", "face", "smiley face"]
        self.assertEqual([r.value for r in parse("the eiffel tower, 2 teddy bears and a t-shirt", cats).items],
                         ["The Eiffel Tower", "teddy-bear", "t-shirt"])
        self.assertEqual([r.value for r in parse("a hot air balloon and a face", cats).items],
                         ["hot air balloon", "face"])
        self.assertEqual(normalize("The Great Wall of China"), "great wall of china")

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
        s = Session(PenGPT(self.ckpt, seed=0, classifier_path=None), self.tmp.name, preview=False)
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


class TestPipeline(unittest.TestCase):
    """End-to-end runs of the training scripts on a tiny dataset."""

    def test_train_resume_classify_evaluate(self):
        from pengpt import classifier, train
        from pengpt import evaluate as evaluate_mod
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "d.pt")
            tiny_dataset(data, ["cat", "sun", "tree"], n_per_class=12)
            gen = os.path.join(tmp, "g.pt")
            common = ["--data", data, "--out", gen, "--hidden", "8", "--emb", "4", "--n-mix", "2",
                      "--batch", "8", "--device", "cpu", "--val", "4"]
            train.main(common + ["--epochs", "1"])
            self.assertTrue(os.path.exists(gen))
            train.main(common + ["--epochs", "2", "--resume", os.path.join(tmp, "g.last.pt")])
            self.assertEqual(torch.load(os.path.join(tmp, "g.last.pt"), weights_only=False)["epoch"], 2)
            clf = os.path.join(tmp, "c.pt")
            classifier.main(["--data", data, "--out", clf, "--per-class", "8", "--val-per-class", "2",
                             "--epochs", "1", "--batch", "8", "--width", "4", "--workers", "1",
                             "--device", "cpu"])
            report = os.path.join(tmp, "r.json")
            evaluate_mod.main(["--ckpt", gen, "--classifier", clf, "--per-class", "4", "--best-of", "2",
                               "--device", "cpu", "--out", report])
            self.assertTrue(os.path.exists(report))
            engine = PenGPT(gen, seed=0, classifier_path=clf)
            self.assertIsNotNone(engine.classifier)
            self.assertTrue(isinstance(engine.draw("sun"), list))


if __name__ == "__main__":
    unittest.main()
