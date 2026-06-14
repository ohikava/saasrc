"""Bert4Rec — bidirectional masked-LM recommendation (Sun et al., 2019).

Same transformer block as SASRec but **without** the causal mask: every position
attends in both directions. Instead of predicting next-item, a fraction of the
input is replaced by a special ``[MASK]`` token and the model reconstructs those
positions (the Cloze objective). At eval time a ``[MASK]`` is appended to the
sequence and the model scores candidates for it.

The ``[MASK]`` token gets id ``num_items + 1``; the embedding table has
``num_items + 2`` rows (0 = padding, 1..N = items, N+1 = mask).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from recsys.models.layers import TransformerBlock


class Bert4Rec(nn.Module):
    task = "masked"

    def __init__(
        self,
        num_items: int,
        maxlen: int,
        d_model: int = 64,
        n_blocks: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
        mask_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.maxlen = maxlen
        self.mask_prob = mask_prob
        self.mask_id = num_items + 1
        # +2 rows: padding (0) and the mask token (num_items + 1).
        self.item_emb = nn.Embedding(num_items + 2, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, dropout, activation="gelu")
            for _ in range(n_blocks)
        )
        self.final_ln = nn.LayerNorm(d_model, eps=1e-8)
        self._init_weights()

    @classmethod
    def from_config(cls, cfg: dict) -> "Bert4Rec":
        m = cfg["model"]
        return cls(
            num_items=cfg["num_items"],
            maxlen=cfg["data"]["maxlen"],
            d_model=m["d_model"],
            n_blocks=m["n_blocks"],
            n_heads=m["n_heads"],
            dropout=m["dropout"],
            mask_prob=m.get("mask_prob", 0.2),
        )

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, L) (may contain mask_id) -> hidden states (B, L, D)."""
        b, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).unsqueeze(0).expand(b, length)
        x = self.emb_dropout(self.item_emb(tokens) + self.pos_emb(positions))
        pad_mask = tokens == 0
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, causal=False, key_padding_mask=pad_mask)
        return self.final_ln(x)

    def apply_mask(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace a random ``mask_prob`` of non-pad tokens with ``[MASK]``.

        Returns the corrupted input and a label tensor holding the original ids at
        masked positions (0 elsewhere) — the loss only sees masked positions.
        """
        valid = tokens != 0
        rand = torch.rand_like(tokens, dtype=torch.float)
        masked = valid & (rand < self.mask_prob)
        # Guarantee at least one masked position per row so the loss is non-empty.
        empty_rows = valid.any(dim=1) & ~masked.any(dim=1)
        if empty_rows.any():
            last_valid = (tokens != 0).float().cumsum(1).argmax(1)  # last real token
            masked[empty_rows, last_valid[empty_rows]] = True
        labels = torch.where(masked, tokens, torch.zeros_like(tokens))
        corrupted = torch.where(masked, torch.full_like(tokens, self.mask_id), tokens)
        return corrupted, labels

    def item_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        return self.item_emb(ids)

    def all_item_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # Exclude padding (0) and mask (last) columns from the catalogue logits.
        return hidden @ self.item_emb.weight[:-1].t()

    @torch.no_grad()
    def predict(self, tokens: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Score ``candidates`` at the last position (the appended ``[MASK]``)."""
        hidden = self.forward(tokens)[:, -1, :]
        cand_emb = self.item_emb(candidates)
        return (hidden.unsqueeze(1) * cand_emb).sum(-1)
