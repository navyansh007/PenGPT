"""PenGPT model: a small class-conditioned LSTM that moves a pen.

At every step the model predicts the next pen movement (dx, dy) as a mixture of
2D Gaussians, plus the pen state (down, lifted or finished). This is the
decoder half of Sketch-RNN without the encoder, about 1.3M parameters at the default size.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PenGPT(nn.Module):
    """Class-conditioned LSTM with a mixture density output head.

    Args:
        n_classes: Number of drawable categories.
        emb: Size of the category embedding.
        hidden: LSTM hidden size.
        n_mix: Number of Gaussian mixture components.
    """

    def __init__(self, n_classes, emb=64, hidden=256, n_mix=8):
        super().__init__()
        self.config = dict(n_classes=n_classes, emb=emb, hidden=hidden, n_mix=n_mix)
        self.n_mix = n_mix
        self.embed = nn.Embedding(n_classes, emb)
        self.init_state = nn.Linear(emb, 2 * hidden)
        self.lstm = nn.LSTM(5 + emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 6 * n_mix + 3)

    def forward(self, x, cls, state=None):
        """Runs the LSTM over a stroke-5 sequence.

        Args:
            x: Stroke-5 input of shape (B, T, 5).
            cls: Category indices of shape (B,).
            state: Optional LSTM ``(h, c)`` state. Derived from the category
                embedding when omitted.

        Returns:
            A tuple ``(params, state)`` where ``params`` has shape
            (B, T, 6 * n_mix + 3).
        """
        e = self.embed(cls)
        if state is None:
            h, c = torch.tanh(self.init_state(e)).chunk(2, dim=-1)
            state = (h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous())
        inp = torch.cat([x, e.unsqueeze(1).expand(-1, x.size(1), -1)], dim=-1)
        out, state = self.lstm(inp, state)
        return self.head(out), state

    def split(self, y):
        """Splits raw head output into mixture and pen parameters.

        Args:
            y: Output of :meth:`forward`.

        Returns:
            Tuple ``(pi, mu_x, mu_y, log_sx, log_sy, rho, pen_logits)``.
        """
        M = self.n_mix
        pi, mx, my, lsx, lsy, rho = y[..., :6 * M].split(M, dim=-1)
        lsx, lsy = lsx.clamp(-6, 3), lsy.clamp(-6, 3)
        return pi, mx, my, lsx, lsy, torch.tanh(rho) * 0.95, y[..., 6 * M:]


def loss_fn(model, y, target, lengths):
    """Computes the offset negative log-likelihood plus pen-state cross-entropy.

    Args:
        model: The :class:`PenGPT` that produced ``y``.
        y: Model output of shape (B, T, 6 * n_mix + 3).
        target: Stroke-5 targets of shape (B, T, 5).
        lengths: Number of real points per sequence, shape (B,).

    Returns:
        Tuple ``(loss, offset_loss, pen_loss)``; the last two are floats.
    """
    pi, mx, my, lsx, lsy, rho, pen = model.split(y)
    dx, dy = target[..., 0:1], target[..., 1:2]
    zx, zy = (dx - mx) / lsx.exp(), (dy - my) / lsy.exp()
    one_m_r2 = 1 - rho ** 2
    log_n = (-(zx ** 2 + zy ** 2 - 2 * rho * zx * zy) / (2 * one_m_r2)
             - lsx - lsy - 0.5 * torch.log(one_m_r2) - math.log(2 * math.pi))
    log_p = torch.logsumexp(F.log_softmax(pi, -1) + log_n, dim=-1)
    T = target.size(1)
    mask = (torch.arange(T, device=y.device)[None] < lengths[:, None]).float()
    offset_loss = -(log_p * mask).sum() / mask.sum()
    pen_loss = F.cross_entropy(pen.reshape(-1, 3), target[..., 2:].argmax(-1).reshape(-1))
    return offset_loss + pen_loss, offset_loss.item(), pen_loss.item()


@torch.no_grad()
def sample(model, cls_idx, scale, temperature=0.4, max_len=120, rng=None, pen_temperature=1.0):
    """Generates one drawing of a category.

    Args:
        model: A trained :class:`PenGPT`.
        cls_idx: Category index to draw.
        scale: Offset scale used during preprocessing.
        temperature: Sampling temperature for pen movements; lower is neater,
            higher is wilder.
        max_len: Maximum number of pen steps.
        rng: Optional ``numpy.random.Generator``.
        pen_temperature: Sampling temperature for the pen state. Kept near 1
            so that low movement temperatures still lift the pen and finish.

    Returns:
        List of strokes, each an (N, 2) array in canvas units with y pointing down.
    """
    rng = rng or np.random.default_rng()
    model.eval()
    dev = next(model.parameters()).device
    x = torch.zeros(1, 1, 5, device=dev)
    x[0, 0, 2] = 1.0
    cls = torch.tensor([cls_idx], device=dev)
    state, pts = None, []
    for _ in range(max_len):
        y, state = model(x, cls, state)
        pi, mx, my, lsx, lsy, rho, pen = (t[0, 0].cpu().double().numpy() for t in model.split(y))
        p = np.exp((pi - pi.max()) / temperature)
        p /= p.sum()
        k = rng.choice(len(p), p=p)
        sx, sy = np.exp(lsx[k]) * np.sqrt(temperature), np.exp(lsy[k]) * np.sqrt(temperature)
        cov = [[sx * sx, rho[k] * sx * sy], [rho[k] * sx * sy, sy * sy]]
        dx, dy = rng.multivariate_normal([mx[k], my[k]], cov)
        q = np.exp((pen - pen.max()) / pen_temperature)
        q /= q.sum()
        pen_state = rng.choice(3, p=q)
        if pen_state == 2:
            break
        pts.append((dx, dy, float(pen_state == 1)))
        x = torch.zeros(1, 1, 5, device=dev)
        x[0, 0, 0], x[0, 0, 1], x[0, 0, 2 + pen_state] = float(dx), float(dy), 1.0
    return stroke3_to_strokes(np.array(pts).reshape(-1, 3), scale)


def stroke3_to_strokes(s3, scale=1.0):
    """Converts a stroke-3 sequence to absolute-coordinate strokes.

    Args:
        s3: Array of shape (N, 3) with rows (dx, dy, pen_lifted).
        scale: Factor applied to the offsets.

    Returns:
        List of (K, 2) point arrays, one per pen-down stroke.
    """
    if len(s3) == 0:
        return []
    xy = np.cumsum(s3[:, :2] * scale, axis=0)
    strokes, start = [], 0
    for i, lift in enumerate(s3[:, 2]):
        if lift > 0.5:
            strokes.append(xy[start:i + 1])
            start = i + 1
    if start < len(xy):
        strokes.append(xy[start:])
    return [s for s in strokes if len(s) > 0]


def load(path, device="cpu"):
    """Loads a trained checkpoint.

    Args:
        path: Checkpoint file written by :mod:`pengpt.train`.
        device: Torch device to load onto.

    Returns:
        Tuple ``(model, checkpoint_dict)``.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PenGPT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
