"""Shared building blocks: fixed sinusoidal positional encoding, padding-aware mean, SPOTER decoder layer.

Copied from the paper's code (`Src/signert/models/others/utils/`), behaviour unchanged.
"""

import copy
import math
from typing import Optional

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding added after scaling the input by sqrt(d_model), then dropout 0.1."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.scale = math.sqrt(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale + self.pe[:, : x.size(1)].detach()
        return self.dropout(x)


def masked_mean(x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, keepdim: bool = False):
    """Mean over the time axis of `[B, T, D]`, excluding padded positions.

    `padding_mask` is the `[B, T]` bool tensor the encoder receives, True at padded positions. Padding is
    not neutral in this pipeline: collate pads with 0 after the dataset has subtracted 0.5 from every real
    coordinate, so a padded frame is a pose at the body centre rather than an absent one. Averaging it in
    would make a clip's gate depend on the longest clip of its batch. With `padding_mask=None` this is a
    plain mean, which is what a single unpadded clip needs.
    """
    if padding_mask is None:
        return x.mean(dim=1, keepdim=keepdim)
    valid = (~padding_mask).unsqueeze(-1).to(x.dtype)  # [B, T, 1]
    total = (x * valid).sum(dim=1, keepdim=keepdim)
    count = valid.sum(dim=1, keepdim=keepdim).clamp(min=1.0)
    return total / count


class _DummySelfAttn:
    def __init__(self, batch_first: bool):
        self.batch_first = batch_first


def clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class SPOTERTransformerDecoderLayer(nn.TransformerDecoderLayer):
    """SPOTER's decoder layer: the standard one without the (redundant) self-attention block."""

    def __init__(self, d_model, nhead, dim_feedforward, dropout, activation, batch_first):
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation, batch_first)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        del self.self_attn
        # Kept for compatibility with the TransformerDecoderLayer interface of recent torch versions.
        object.__setattr__(self, "self_attn", _DummySelfAttn(batch_first))

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal=None,
        memory_is_causal=None,
    ) -> torch.Tensor:
        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            tgt, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt
