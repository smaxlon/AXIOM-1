"""Fixed right-aligned operand place features. No answer information is used."""

from copy import deepcopy
import re

import torch
from torch import Tensor, nn

from model import AxiomTransformer


NO_PLACE = -1
PROMPT = re.compile(r"([0-9]+)\+([0-9]+)=")


def prompt_places(prompt: str, *, swapped: bool = False) -> list[int]:
    """Align decimal exponents with the tokenizer's BOS and prompt tokens."""
    parsed = PROMPT.fullmatch(prompt)
    if parsed is None:
        raise ValueError(f"Invalid addition prompt: {prompt}")
    a, b = parsed.groups()

    def places(operand: str) -> list[int]:
        indices = list(range(len(operand)))
        return indices if swapped else indices[::-1]

    return [NO_PLACE, *places(a), NO_PLACE, *places(b), NO_PLACE]


def place_tensor(rows: list[list[int]], width: int) -> Tensor:
    if any(len(row) > width for row in rows):
        raise ValueError("Annotations do not fit the input tensor")
    return torch.tensor([row + [NO_PLACE] * (width - len(row)) for row in rows], dtype=torch.long)


def build_place_table(context: int, width: int) -> Tensor:
    if width < 2 or width % 2:
        raise ValueError("The fixed place code requires an even model width")
    frequency = 2 ** torch.linspace(0.0, -4.0, width // 2)
    phase = torch.outer(torch.arange(context, dtype=torch.float32), frequency)
    codes = 0.02 * torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
    return torch.cat((torch.zeros(1, width), codes))


class PlaceValueTransformer(nn.Module):
    """Copy the learnable decoder and add a fixed feature before its first block."""

    def __init__(self, base: AxiomTransformer):
        super().__init__()
        clone = deepcopy(base)
        self.config = clone.config
        self.token_embedding = clone.token_embedding
        self.position_embedding = clone.position_embedding
        self.blocks = clone.blocks
        self.norm = clone.norm
        self.output = clone.output
        self.register_buffer("place_table", build_place_table(self.config.context_size, self.config.width),
                             persistent=False)

    def forward(self, inputs: tuple[Tensor, Tensor]) -> Tensor:
        ids, places = inputs
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.config.context_size or places.shape != ids.shape:
            raise ValueError("Expected aligned [batch, length] tensors within the configured context")
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = x + self.place_table[places + 1]
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x))
