"""Model zoo for the Temporal Transformer academic risk framework.

Section III.G hyperparameters (Table 3):
  encoder layers 4 | attention heads 8 | embedding dim 128 | feed-forward dim 256
  dropout 0.2 | batch size 32 | learning rate 0.001 | Adam | 50 epochs
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class EncoderBlock(nn.Module):
    """Pre-LN encoder block: multi-head self-attention + feed-forward with residual
    connections, recording attention weights for interpretability.

    Pre-LN keeps the residual stream's scale intact, so mean-pooling across weeks
    stays informative. The post-LN variant normalises every timestep to zero mean,
    which pooling then annihilates — the head deviates near zero and BCE sits at ln 2.
    """

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float, attn_dropout: float = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=attn_dropout or dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        self.attention = attn_weights.detach()
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class TemporalTransformer(nn.Module):
    """Input embedding -> positional encoding -> encoder blocks -> pooling -> sigmoid risk head."""

    def __init__(self, n_features: int, d_model: int = 128, n_heads: int = 8,
                 n_layers: int = 4, ff_dim: int = 256, dropout: float = 0.2,
                 attn_dropout: float = 0.1, use_positional_encoding: bool = True):
        super().__init__()
        self.input_embedding = nn.Linear(n_features, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model) if use_positional_encoding else None
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, ff_dim, dropout, attn_dropout)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_embedding(x)
        if self.pos_encoding is not None:
            h = self.pos_encoding(h)
        for block in self.blocks:
            h = block(h)
        # pool first, then normalise: normalising each timestep to zero mean would
        # make the pooled vector zero and collapse the head's logits to ~0
        pooled = h.mean(dim=1)
        pooled = self.norm(pooled)
        return self.classifier(self.dropout(pooled)).squeeze(-1)

    def attention_over_time(self, x: torch.Tensor) -> np.ndarray:
        """Attention mass received by each week, averaged over heads, queries and blocks."""
        self.eval()
        with torch.no_grad():
            self.forward(x)
        weights = [b.attention for b in self.blocks if b.attention is not None]
        if not weights:
            return np.zeros((x.size(0), x.size(1)), dtype=np.float32)
        per_week = torch.stack([w.mean(dim=(0, 1)) for w in weights]).mean(dim=0)  # (T,)
        return per_week.cpu().numpy().astype(np.float32)


class RecurrentClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2, kind: str = "lstm"):
        super().__init__()
        cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.embed = nn.Linear(n_features, hidden)
        self.rnn = cls(hidden, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.embed(x))
        return self.classifier(self.dropout(out[:, -1])).squeeze(-1)


def summarise_sequences(X: np.ndarray) -> np.ndarray:
    """Collapse each 12-step trajectory to a static snapshot (mean/std/min/max)."""
    return np.concatenate(
        [X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1)], axis=1
    ).astype(np.float32)


def fit_logistic(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(X_train, y_train)


def fit_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, max_depth=14, class_weight="balanced",
                                  n_jobs=-1, random_state=42).fit(X_train, y_train)
