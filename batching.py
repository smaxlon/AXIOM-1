"""Answer-only causal language-model batches for the existing addition records."""

import torch
from torch import Tensor

from tokenizer import Tokenizer


IGNORE_INDEX = -100


def make_batch(
    rows: list[dict[str, str]], context_size: int, tokenizer: Tokenizer
) -> tuple[Tensor, Tensor]:
    if not rows:
        raise ValueError("A batch needs at least one record")
    sequences = [tokenizer.encode(row["prompt"] + row["answer"]) for row in rows]
    length = max(len(ids) - 1 for ids in sequences)
    if length > context_size:
        raise ValueError("Sequence exceeds the model context")

    inputs, targets = [], []
    for row, ids in zip(rows, sequences, strict=True):
        padding = length - (len(ids) - 1)
        prefix_labels = len(tokenizer.encode(row["prompt"], end=False)) - 1
        shifted = ids[1:]
        shifted[:prefix_labels] = [IGNORE_INDEX] * prefix_labels
        inputs.append(ids[:-1] + [tokenizer.pad_id] * padding)
        targets.append(shifted + [IGNORE_INDEX] * padding)
    # Padding is on the right, so every real query sees only non-padding keys.
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)
