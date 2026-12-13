# PenGPT

A small neural network that draws things with a pen. You tell it what to draw and it sketches it
one stroke at a time. I made it to learn how generative models work, and wrote it from scratch in
PyTorch.

![demo](docs/demo.gif)

Try it here: https://navyansh007-pengpt.static.hf.space

## How it works

- **Data:** 70,000 drawings for each of 33 subjects from Google's
  [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset, stored as pen strokes.
- **Model:** a 2-layer LSTM (13M parameters) that predicts where the pen moves next and when it lifts
  or stops, based on [Sketch-RNN](https://arxiv.org/abs/1704.03477).
- **Picking:** every object is drawn 8 times and a small CNN classifier keeps the best one.
- **Chat:** a simple rule-based parser for things like "draw three small stars and a big moon" or
  `write "hello"`.
- **Web app:** the models are exported to ONNX and run in the browser with onnxruntime-web, so there
  is no backend.

It can draw: line, circle, square, triangle, hexagon, star, diamond, zigzag, squiggle, cat, dog, fish,
bird, butterfly, house, tree, flower, sun, moon, cloud, rainbow, lightning, mountain, car, sailboat,
airplane, apple, cup, key, umbrella, clock, snowman, smiley face.

## Running it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pengpt                     # chat in the terminal
```

Web version:

```bash
cd web && npm install && npm run dev
```

The trained models are in `checkpoints/`, so there's nothing to train before trying it.

## Training

I trained it on a Colab GPU with `notebooks/train_colab.ipynb` (about an hour on an A100):

```bash
python -m pengpt.data --per-class 70000 --workers 16 --no-cache --out data/full.pt
python -m pengpt.classifier --data data/full.pt --per-class 10000 --val-per-class 300 --epochs 12 --width 48
python -m pengpt.train --data data/full.pt --hidden 1024 --layers 2 --n-mix 20 --dropout 0.1 --batch 256 --epochs 26
python -m pengpt.evaluate --per-class 48
```

To use new checkpoints in the web app, export them with `python scripts/export_onnx.py`
(needs `pip install onnx onnxruntime`).

The classifier recognizes 98% of the generated drawings.

## Tests

```bash
.venv/bin/python -m unittest
```

## Credits

Drawings from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
(CC BY 4.0). Model based on Ha & Eck, "A Neural Representation of Sketch Drawings" (2017).
