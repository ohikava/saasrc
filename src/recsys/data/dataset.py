"""Sequence datasets with leave-one-out splitting.

Leave-one-out (the SASRec/Bert4Rec protocol): for each user the last item is the
test target, the second-to-last is validation, everything before is training.

Sequences are **left-padded** to ``maxlen`` with id ``0`` so the prediction
position is always the last column — both models read their answer from there.

Two training tasks share this module:

* ``causal`` (SASRec): the target at position ``t`` is the input at ``t+1``.
  ``__getitem__`` returns ``(tokens, labels)`` already shifted.
* ``masked`` (Bert4Rec): returns the raw training sequence; masking is applied
  dynamically in the train loop (so each epoch sees different masks).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


def left_pad(seq: list[int], maxlen: int) -> np.ndarray:
    """Keep the last ``maxlen`` items, left-pad with zeros to length ``maxlen``."""
    seq = seq[-maxlen:]
    out = np.zeros(maxlen, dtype=np.int64)
    out[maxlen - len(seq):] = seq
    return out


class SeqDataset(Dataset):
    """Per-user training examples for one task."""

    def __init__(self, user_seqs: dict[int, list[int]], maxlen: int, task: str) -> None:
        assert task in ("causal", "masked")
        self.maxlen = maxlen
        self.task = task
        # Need >= 3 items to form a training pair (after holding out valid + test).
        self.examples = [s for s in user_seqs.values() if len(s) >= 3]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        seq = self.examples[idx]
        train_seq = seq[:-2]  # hold out valid (seq[-2]) and test (seq[-1])
        if self.task == "causal":
            tokens = left_pad(train_seq[:-1], self.maxlen)
            labels = left_pad(train_seq[1:], self.maxlen)
            return torch.from_numpy(tokens), torch.from_numpy(labels)
        tokens = left_pad(train_seq, self.maxlen)
        return torch.from_numpy(tokens)


class EvalDataset(Dataset):
    """Leave-one-out evaluation examples.

    For ``masked`` task we append a ``mask_id`` placeholder as the final token so
    Bert4Rec predicts it; SASRec uses the last real item directly.
    """

    def __init__(
        self,
        user_seqs: dict[int, list[int]],
        maxlen: int,
        mode: str,
        task: str,
        mask_id: int | None = None,
    ) -> None:
        assert mode in ("valid", "test")
        assert task in ("causal", "masked")
        if task == "masked" and mask_id is None:
            raise ValueError("masked eval needs a mask_id")
        self.maxlen = maxlen
        self.mode = mode
        self.task = task
        self.mask_id = mask_id
        self.users, self.inputs, self.targets, self.seen = [], [], [], []
        for user, seq in user_seqs.items():
            if len(seq) < 3:
                continue
            if mode == "valid":
                history, target = seq[:-2], seq[-2]
            else:
                history, target = seq[:-1], seq[-1]
            self.users.append(user)
            self.inputs.append(history)
            self.targets.append(target)
            self.seen.append(set(seq))  # exclude all known items from negatives

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        history = self.inputs[idx]
        if self.task == "masked":
            history = history + [self.mask_id]  # predict the trailing mask
        tokens = left_pad(history, self.maxlen)
        return idx, torch.from_numpy(tokens), self.targets[idx]
