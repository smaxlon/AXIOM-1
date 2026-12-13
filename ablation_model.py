"""RoPE variant for the paired AXIOM-1 position-encoding experiment."""

from copy import deepcopy

import torch
from torch import Tensor, nn

from model import AxiomTransformer, CausalSelfAttention


def rotate_pairs(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class RotaryAttention(nn.Module):
    def __init__(self, source: CausalSelfAttention):
        super().__init__()
        self.heads = source.heads
        self.head_width = source.head_width
        if self.head_width % 2:
            raise ValueError("RoPE needs an even head width")
        self.qkv = source.qkv
        self.proj = source.proj
        self.register_buffer("allowed", source.allowed, persistent=False)
        frequency = 10000.0 ** (-torch.arange(0, self.head_width, 2) / self.head_width)
        phase = torch.outer(torch.arange(self.allowed.size(0)), frequency)
        self.register_buffer("cosine", phase.cos(), persistent=False)
        self.register_buffer("sine", phase.sin(), persistent=False)

    def forward(self, x: Tensor, trace: dict | None = None) -> Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cosine = self.cosine[:length].to(x.dtype)
        sine = self.sine[:length].to(x.dtype)
        query = rotate_pairs(query, cosine, sine)
        key = rotate_pairs(key, cosine, sine)
        scores = (query @ key.transpose(-2, -1)) * self.head_width ** -0.5
        allowed = self.allowed[:length, :length]
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        combined = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        result = self.proj(combined)
        if trace is not None:
            trace.update(allowed=allowed, attention=weights.detach(), scores=list(scores.shape))
        return result


class RotaryTransformer(nn.Module):
    def __init__(self, absolute: AxiomTransformer):
        super().__init__()
        clone = deepcopy(absolute)
        self.config = clone.config
        self.token_embedding = clone.token_embedding
        self.blocks = clone.blocks
        self.norm = clone.norm
        self.output = clone.output
        for block in self.blocks:
            block.attention = RotaryAttention(block.attention)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.context_size:
            raise ValueError("Expected input shape [batch, length] within the configured context")
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x))
