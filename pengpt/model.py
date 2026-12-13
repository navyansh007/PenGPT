"""PenGPT model: a class-conditioned LSTM that moves a pen."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PenGPT(nn.Module):
    """Class-conditioned LSTM with a mixture density output head."""

    def __init__(self, n_classes, emb=64, hidden=256, n_mix=8, layers=1, dropout=0.0):
        super().__init__()
        self.config = dict(n_classes=n_classes, emb=emb, hidden=hidden, n_mix=n_mix,
                           layers=layers, dropout=dropout)
        self.n_mix = n_mix
        self.layers = layers
        self.embed = nn.Embedding(n_classes, emb)
        self.init_state = nn.Linear(emb, 2 * hidden * layers)
        self.lstm = nn.LSTM(5 + emb, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 6 * n_mix + 3)

    def forward(self, x, cls, state=None):
        """Runs the LSTM over a stroke-5 sequence."""
        e = self.embed(cls)
        if state is None:
            hc = torch.tanh(self.init_state(e)).view(e.size(0), 2, self.layers, -1)
            state = (hc[:, 0].transpose(0, 1).contiguous(), hc[:, 1].transpose(0, 1).contiguous())
        inp = torch.cat([x, e.unsqueeze(1).expand(-1, x.size(1), -1)], dim=-1)
        out, state = self.lstm(inp, state)
        return self.head(self.drop(out)), state

    def split(self, y):
        """Splits raw head output into mixture and pen parameters."""
        M = self.n_mix
        pi, mx, my, lsx, lsy, rho = y[..., :6 * M].split(M, dim=-1)
        lsx, lsy = lsx.clamp(-6, 3), lsy.clamp(-6, 3)
        return pi, mx, my, lsx, lsy, torch.tanh(rho) * 0.95, y[..., 6 * M:]


def loss_fn(model, y, target, lengths):
    """Computes the offset negative log-likelihood plus pen-state cross-entropy."""
    pi, mx, my, lsx, lsy, rho, pen = model.split(y.float())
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
    return offset_loss + pen_loss, offset_loss.detach(), pen_loss.detach()


@torch.no_grad()
def sample_batch(model, cls_idx, n, scale, temperature=0.4, max_len=120, rng=None,
                 pen_temperature=1.0):
    """Generates ``n`` drawings of one category in a single batched pass."""
    rng = rng or np.random.default_rng()
    model.eval()
    dev = next(model.parameters()).device
    cls = torch.as_tensor(cls_idx if isinstance(cls_idx, (list, tuple)) else [cls_idx] * n, device=dev)
    x = torch.zeros(n, 1, 5, device=dev)
    x[:, 0, 2] = 1.0
    state = None
    out = np.zeros((n, max_len, 3))
    length = np.full(n, max_len)
    alive = np.ones(n, dtype=bool)
    for t in range(max_len):
        y, state = model(x, cls, state)
        pi, mx, my, lsx, lsy, rho, pen = (v[:, 0].double().cpu().numpy() for v in model.split(y.float()))
        logits = pi / temperature
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        k = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
        r = np.arange(n)
        sx = np.exp(lsx[r, k]) * math.sqrt(temperature)
        sy = np.exp(lsy[r, k]) * math.sqrt(temperature)
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
        rk = rho[r, k]
        dx = mx[r, k] + sx * z1
        dy = my[r, k] + sy * (rk * z1 + np.sqrt(1 - rk ** 2) * z2)
        q = np.exp((pen - pen.max(1, keepdims=True)) / pen_temperature)
        q /= q.sum(1, keepdims=True)
        state_idx = (q.cumsum(1) > rng.random((n, 1))).argmax(1)
        ended = alive & (state_idx == 2)
        length[ended] = t
        alive &= ~ended
        out[:, t] = np.stack([dx, dy, state_idx == 1], 1)
        if not alive.any():
            break
        x = torch.zeros(n, 1, 5, device=dev)
        x[:, 0, 0] = torch.as_tensor(dx, dtype=torch.float32, device=dev)
        x[:, 0, 1] = torch.as_tensor(dy, dtype=torch.float32, device=dev)
        x[r, 0, 2 + np.minimum(state_idx, 1)] = 1.0
    return [stroke3_to_strokes(out[i, :length[i]], scale) for i in range(n)]


def sample(model, cls_idx, scale, temperature=0.4, max_len=120, rng=None, pen_temperature=1.0):
    """Generates one drawing of a category."""
    return sample_batch(model, cls_idx, 1, scale, temperature, max_len, rng, pen_temperature)[0]


def stroke3_to_strokes(s3, scale=1.0):
    """Converts a stroke-3 sequence to absolute-coordinate strokes."""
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
    """Loads a trained checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PenGPT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
