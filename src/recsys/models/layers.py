"""Transformer blocks written from scratch (no ``nn.TransformerEncoder``).

We implement multi-head scaled-dot-product attention by hand so the causal vs
bidirectional difference between SASRec and Bert4Rec is explicit and auditable.
Blocks use the pre-LN residual convention (``x + sublayer(LN(x))``), which is
stable to train and standard in modern transformer code.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                       # (B, L, D)
        causal: bool,
        key_padding_mask: torch.Tensor | None,  # (B, L) bool, True = padding
    ) -> torch.Tensor:
        b, length, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (B, H, L, d_head)
        q = q.view(b, length, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, length, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, length, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, L, L)
        if causal:
            # position i may attend only to j <= i.
            causal_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        attn = F.softmax(scores, dim=-1)
        # A query that is fully masked (e.g. a padding row) softmaxes to NaN; zero it.
        attn = torch.nan_to_num(attn)
        attn = self.dropout(attn)
        out = attn @ v  # (B, H, L, d_head)
        out = out.transpose(1, 2).reshape(b, length, d)
        return self.out(out)


class PointwiseFFN(nn.Module):
    def __init__(self, d_model: int, dropout: float, activation: str = "relu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.act = F.gelu if activation == "gelu" else F.relu
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.dropout(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """Pre-LN self-attention block, shared by both models (``causal`` toggles the mask)."""

    def __init__(
        self, d_model: int, n_heads: int, dropout: float, activation: str = "relu"
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=1e-8)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = PointwiseFFN(d_model, dropout, activation)

    def forward(
        self, x: torch.Tensor, causal: bool, key_padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), causal, key_padding_mask)
        x = x + self.ffn(self.ln2(x))
        return x
