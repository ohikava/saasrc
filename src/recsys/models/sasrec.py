"""SASRec — Self-Attentive Sequential Recommendation (Kang & McAuley, 2018).

A causal (left-to-right) transformer over an item sequence. The hidden state at
position ``t`` is trained to predict item ``t+1``; output scores reuse the input
item embedding table (weight tying), so a score is just a dot product between the
sequence state and a candidate item's embedding.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from recsys.models.layers import TransformerBlock


class SASRec(nn.Module):
    task = "causal"

    def __init__(
        self,
        num_items: int,
        maxlen: int,
        d_model: int = 50,
        n_blocks: int = 2,
        n_heads: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.maxlen = maxlen
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, dropout, activation="relu")
            for _ in range(n_blocks)
        )
        self.final_ln = nn.LayerNorm(d_model, eps=1e-8)
        self._init_weights()

    @classmethod
    def from_config(cls, cfg: dict) -> "SASRec":
        m = cfg["model"]
        return cls(
            num_items=cfg["num_items"],
            maxlen=cfg["data"]["maxlen"],
            d_model=m["d_model"],
            n_blocks=m["n_blocks"],
            n_heads=m["n_heads"],
            dropout=m["dropout"],
        )

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()  # keep padding embedding at zero

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, L) -> hidden states (B, L, D)."""
        b, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).unsqueeze(0).expand(b, length)
        x = self.emb_dropout(self.item_emb(tokens) + self.pos_emb(positions))
        pad_mask = tokens == 0
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, causal=True, key_padding_mask=pad_mask)
        return self.final_ln(x)

    def item_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """Look up output embeddings (weight-tied with the input table)."""
        return self.item_emb(ids)

    def all_item_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scores against the full catalogue — used by the full-softmax loss."""
        return hidden @ self.item_emb.weight.t()

    @torch.no_grad()
    def predict(self, tokens: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Score ``candidates`` (B, C) using the representation at the last position."""
        hidden = self.forward(tokens)[:, -1, :]          # (B, D)
        cand_emb = self.item_emb(candidates)             # (B, C, D)
        return (hidden.unsqueeze(1) * cand_emb).sum(-1)  # (B, C)
