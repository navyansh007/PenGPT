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
| Dataset | `pengpt/data.py` | Streams 3,000 drawings per category from Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset (33 categories, about 100k drawings). Every drawing is a sequence of hand-drawn pen strokes. |
| Model | `pengpt/model.py` | A class-conditioned LSTM (about 1.3M parameters, 5 MB). At each step it predicts the next pen move `(dx, dy)` as a mixture of Gaussians and whether the pen stays down, lifts or finishes. This is the decoder half of Sketch-RNN. |
| Training | `pengpt/train.py` | Trains on CPU, CUDA or Apple MPS. One epoch takes about 70 s on an M-series Mac with MPS. |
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

A trained checkpoint is included at `checkpoints/pengpt.pt` (30 epochs on a Kaggle GPU, validation
loss 0.32), so you can skip the last two steps.

When drawing, PenGPT samples up to 6 candidates per object and keeps the one with the lowest scribble
score (the share of the pen path bunched into one small area). This filters out the tangled loops
the model sometimes produces.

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
