# PenGPT

A tiny generative model, written from scratch in PyTorch, that draws objects, shapes and text
with hand-drawn pen strokes. You chat with it on the command line.

```
you> draw a house, two trees and a sun and write "home"
PenGPT: Here you go: a house, 2 trees, a sun and the words "home".
<braille preview of the drawing>
(saved to outputs/drawing_001.png)
```

## How it works

| Part | File | What it does |
|---|---|---|
| Dataset | `pengpt/data.py` | Streams drawings from Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset (33 categories; the shipped model uses 70,000 per category, 2.3M in total). Every drawing is a sequence of hand-drawn pen strokes. |
| Model | `pengpt/model.py` | A class-conditioned 2-layer LSTM (1024 units, 20 mixture components, 13.3M parameters). At each step it predicts the next pen move `(dx, dy)` as a mixture of Gaussians and whether the pen stays down, lifts or finishes. This is the decoder half of Sketch-RNN. |
| Training | `pengpt/train.py` | Trains on CPU, CUDA (mixed precision) or Apple MPS, with an optional time budget and resume. |
| Judge | `pengpt/classifier.py`, `pengpt/evaluate.py` | A small CNN trained on real sketches (96% top-1). It picks the best of several attempts and measures how recognizable generated drawings are. |
| Text | `pengpt/primitives.py`, `pengpt/font.py` | Writes letters, digits and punctuation with line and arc primitives plus a hand wobble. |
| Canvas | `pengpt/canvas.py` | Lays drawings out in rows with text below. Renders to PNG and to a braille preview in the terminal. |
| Chat | `pengpt/parser.py`, `pengpt/chat.py` | A rule-based parser that reads counts, sizes, aliases, plurals, typos and quoted text, plus the command-line chatbot. |

Drawable categories: line, circle, square, triangle, hexagon, star, diamond, zigzag, squiggle, cat,
dog, fish, bird, butterfly, house, tree, flower, sun, moon, cloud, rainbow, lightning, mountain, car,
sailboat, airplane, apple, cup, key, umbrella, clock, snowman, smiley face.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pengpt.data            # download and preprocess (~100 MB, ~2 min)
.venv/bin/python -m pengpt.train           # train (~35 min on Apple MPS)
```

Trained checkpoints are included, so you can skip the last two steps:

- `checkpoints/pengpt.pt`: the generator, trained for 26 epochs on 70,000 drawings per category on a
  Colab GPU (about 1 h on an A100), stored in fp16 (27 MB).
- `checkpoints/classifier.pt`: the sketch classifier, 96.1% top-1 on real sketches.

To reproduce them:

```bash
.venv/bin/python -m pengpt.data --per-class 70000 --workers 16 --no-cache --out data/full.pt
.venv/bin/python -m pengpt.classifier --data data/full.pt --per-class 10000 --val-per-class 300 --epochs 12 --width 48
.venv/bin/python -m pengpt.train --data data/full.pt --hidden 1024 --layers 2 --n-mix 20 --dropout 0.1 \
    --batch 256 --epochs 26
.venv/bin/python -m pengpt.evaluate --per-class 48
```

The classifier recognizes 98% of single generated drawings (the old 1-layer, 3,000-per-category
model scored 83%). When drawing, PenGPT samples 8 attempts per object at once and keeps the one the
classifier recognizes most confidently; without a classifier it keeps the least scribbly one.

## Training on a free Kaggle GPU

Training on a laptop works but keeps it busy. A free Kaggle GPU finishes in a few minutes:

1. Run `zip -r dist/pengpt_code.zip pengpt requirements.txt README.md` and upload the zip as a
   new Kaggle dataset (kaggle.com > Datasets > New Dataset). You can also push the repo to GitHub instead.
2. Import `notebooks/kaggle_train.ipynb` into Kaggle (kaggle.com > Code > New Notebook > File > Import Notebook).
3. In **Session options**, set Accelerator to a GPU and turn Internet on. Attach the dataset with
   **Add Input**, or set `REPO_URL` in the first code cell.
4. Run All, then download `pengpt.pt` from the Output panel into `checkpoints/`.

## Chat

```bash
.venv/bin/python -m pengpt                           # interactive
.venv/bin/python -m pengpt --once "draw a cat"       # single message
.venv/bin/python -m pengpt --seed 7 --temp 0.15      # repeatable, neater drawings
```

Things you can say:

- `draw a cat and a house`
- `draw three small stars and a huge sun`
- `write "happy birthday"` or `write hello world`
- `add a tree` (`add`, `also` or `and` at the start keeps the current drawing)
- `undo`, `clear`, `bye`

Commands: `/list`, `/undo`, `/clear`, `/save [file]`, `/temp [value]`, `/seed N`, `/help`, `/quit`.

## Web app

A React frontend (Vite + TypeScript) lives in `web/` and talks to a small standard-library Python
server.

```bash
cd web && npm install && npm run build && cd ..   # build the frontend into web/dist
.venv/bin/python -m pengpt.server                 # open http://localhost:8000
```

For frontend development with hot reload, run the server and `npm run dev` in `web/` at the same time.
Vite forwards `/api` requests to the server on port 8000.

## Deploy

The `Dockerfile` builds the frontend and runs the server with CPU-only PyTorch. It listens on `$PORT`
(default 7860) and needs about 1 GB of memory.

**Hugging Face Spaces (free, recommended)**

1. Create a new Space and choose **Docker** as the SDK.
2. Add this block to the top of the Space's `README.md`:
   ```yaml
   ---
   title: PenGPT
   sdk: docker
   app_port: 7860
   ---
   ```
3. Push this repository to the Space. It builds and goes live at `https://huggingface.co/spaces/<you>/<space>`.

**Render or any Docker host:** create a web service from the repository using the Dockerfile. Render
sets `PORT` for you.

**Locally with Docker:**

```bash
docker build -t pengpt . && docker run -p 7860:7860 pengpt
```

## Tests

```bash
.venv/bin/python -m unittest -v
```
