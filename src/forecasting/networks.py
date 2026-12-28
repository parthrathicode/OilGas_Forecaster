"""
Sequence networks compared in the Model Lab
===========================================
Every network reads the same input (``SEQ_LEN`` days x channels) and emits the whole
30-day path of volatility-scaled log returns in one pass, so differences in the results
come from the architecture and not from the setup.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

SEQ_LEN = 40
HORIZON = 30


class RecurrentNet(nn.Module):
    """LSTM or GRU encoder; ``attention`` pools all time steps instead of taking the last one."""

    def __init__(self, channels, hidden=48, layers=1, dropout=0.2, cell="lstm", attention=False, horizon=HORIZON):
        super().__init__()
        recurrent = nn.LSTM if cell == "lstm" else nn.GRU
        self.encoder = recurrent(channels, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.score = nn.Linear(hidden, 1) if attention else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizon))

    def forward(self, x, return_attention=False):
        states, _ = self.encoder(x)
        if self.score is None:
            pooled, weights = states[:, -1], None
        else:
            weights = torch.softmax(self.score(torch.tanh(states)).squeeze(-1), dim=1)
            pooled = (weights.unsqueeze(-1) * states).sum(dim=1)
        out = self.head(pooled)
        return (out, weights) if return_attention else out


class CausalBlock(nn.Module):
    def __init__(self, inputs, outputs, dilation, dropout, kernel=3):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x):
        hidden = self.drop(torch.relu(self.conv(nn.functional.pad(x, (self.pad, 0)))))
        return hidden + self.skip(x)


class TemporalConvNet(nn.Module):
    """Dilated causal convolutions (dilations 1, 2, 4, 8 cover 31 days)."""

    def __init__(self, channels, hidden=32, layers=4, dropout=0.2, horizon=HORIZON):
        super().__init__()
        self.blocks = nn.Sequential(*[CausalBlock(channels if i == 0 else hidden, hidden, 2 ** i, dropout)
                                      for i in range(layers)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizon))

    def forward(self, x):
        return self.head(self.blocks(x.transpose(1, 2))[:, :, -1])


class TransformerNet(nn.Module):
    """Small encoder-only Transformer with sinusoidal positions."""

    def __init__(self, channels, hidden=32, layers=2, dropout=0.2, heads=4, horizon=HORIZON, seq_len=128):
        super().__init__()
        self.project = nn.Linear(channels, hidden)
        position = torch.arange(seq_len).unsqueeze(1)
        rate = torch.exp(torch.arange(0, hidden, 2) * (-math.log(10000.0) / hidden))
        table = torch.zeros(seq_len, hidden)
        table[:, 0::2], table[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
        self.register_buffer("positions", table)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, horizon))

    def forward(self, x):
        hidden = self.project(x) + self.positions[: x.shape[1]]
        return self.head(self.encoder(hidden)[:, -1])


ARCHITECTURES = {
    "lstm": ("LSTM", lambda c, **k: RecurrentNet(c, cell="lstm", **k)),
    "stacked_lstm": ("Stacked LSTM", lambda c, **k: RecurrentNet(c, cell="lstm", **{"layers": 2, **k})),
    "gru": ("GRU", lambda c, **k: RecurrentNet(c, cell="gru", **k)),
    "attention_lstm": ("Attention LSTM", lambda c, **k: RecurrentNet(c, cell="lstm", attention=True, **k)),
    "tcn": ("Temporal CNN", lambda c, **k: TemporalConvNet(c, **{"hidden": 32, "layers": 4, **k})),
    "transformer": ("Transformer", lambda c, **k: TransformerNet(c, **{"hidden": 32, "layers": 2, **k})),
}


def make_sequences(channels: np.ndarray, origins: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    index = np.asarray(origins)[:, None] + np.arange(-seq_len + 1, 1)[None, :]
    return channels[index].astype(np.float32)


def train_network(arch, X, y, X_val, y_val, *, seed=0, epochs=40, batch=128, lr=1e-3, weight_decay=1e-3,
                  patience=6, params=None):
    """Adam + Huber loss, plateau learning-rate schedule, gradient clipping and early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ARCHITECTURES[arch][1](X.shape[-1], **(params or {}))
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=1.5)
    tensors = [torch.from_numpy(np.asarray(a, dtype=np.float32)) for a in (X, y, X_val, y_val)]
    best, best_state, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    history = {"train": [], "val": [], "lr": []}
    for _ in range(epochs):
        model.train()
        order, running = rng.permutation(len(X)), 0.0
        for start in range(0, len(order), batch):
            rows = torch.from_numpy(order[start:start + batch])
            optimiser.zero_grad()
            loss = loss_fn(model(tensors[0][rows]), tensors[1][rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            running += loss.item() * len(rows)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(tensors[2]), tensors[3]).item()
        schedule.step(val)
        history["train"].append(running / len(order))
        history["val"].append(val)
        history["lr"].append(optimiser.param_groups[0]["lr"])
        if val < best - 1e-5:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_network(model, X) -> np.ndarray:
    with torch.inference_mode():
        return model(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy().astype(np.float64)


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
