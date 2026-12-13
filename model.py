"""A small decoder-only Transformer with explicit causal self-attention."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tokenizer import Tokenizer


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = len(Tokenizer.tokens)
    context_size: int = 16
    width: int = 64
    heads: int = 4
    layers: int = 2
    hidden_width: int = 256

    def __post_init__(self):
        sizes = (self.vocab_size, self.context_size, self.width, self.heads,
                 self.layers, self.hidden_width)
        if any(size < 1 for size in sizes) or self.width % self.heads:
            raise ValueError("Sizes must be positive and width divisible by heads")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.proj = nn.Linear(config.width, config.width)
        allowed = torch.ones(config.context_size, config.context_size, dtype=torch.bool).tril()
        self.register_buffer("allowed", allowed, persistent=False)

    def forward(self, x: Tensor, trace: dict | None = None) -> Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) * self.head_width ** -0.5
        allowed = self.allowed[:length, :length]
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        combined = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        output = self.proj(combined)
        if trace is not None:
            trace.update(
                query=list(query.shape), key=list(key.shape), value=list(value.shape),
                scores=list(scores.shape), allowed=allowed, attention=weights.detach(),
                attention_output=list(output.shape),
            )
        return output


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm_attention = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.norm_feedforward = nn.LayerNorm(config.width)
        self.expand = nn.Linear(config.width, config.hidden_width)
        self.activation = nn.GELU()
        self.contract = nn.Linear(config.hidden_width, config.width)

    def forward(self, x: Tensor, trace: dict | None = None) -> Tensor:
        x = x + self.attention(self.norm_attention(x), trace)
        hidden = self.activation(self.expand(self.norm_feedforward(x)))
        output = x + self.contract(hidden)
        if trace is not None:
            trace.update(feedforward_hidden=list(hidden.shape), block_output=list(output.shape))
        return output


class AxiomTransformer(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_size, config.width)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, input_ids: Tensor, *, trace: dict | None = None) -> Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.context_size:
            raise ValueError("Expected input shape [batch, length] within the configured context")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)
        x = token_vectors + position_vectors
        if trace is not None:
            trace.update(
                input_ids=list(input_ids.shape), token_vectors=list(token_vectors.shape),
                position_vectors=list(position_vectors.shape), combined=list(x.shape), blocks=[],
            )
        for block in self.blocks:
            block_trace = {} if trace is not None else None
            x = block(x, block_trace)
            if trace is not None:
                trace["blocks"].append(block_trace)
        logits = self.output(self.norm(x))
        if trace is not None:
            trace["logits"] = list(logits.shape)
        return logits
