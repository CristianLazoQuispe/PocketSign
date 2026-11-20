"""PocketSign, inference path only: keypoint gate + sinusoidal positional encoding + CLS token +
pre-norm transformer encoder (3 layers in the paper).

Minimal copy of `src/pocketsign/models/pocketsign.py` and `src/pocketsign/models/layers.py` of the code
repository. Parameter names (`importance_predictor` for the gate,
`linear_class` for the head) and arithmetic are unchanged, so the released `model.pth` files load with
`load_state_dict(strict=True)`. `forward_with_gate` also returns the `[B, 192]` gate of each clip.
"""

import math

import torch
from torch import nn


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

    def forward(self, x):
        return self.dropout(x * self.scale + self.pe[:, : x.size(1)])


class PocketSign(nn.Module):
    def __init__(self, num_classes, hidden_dim=192, num_heads=4, num_layers=3, dim_feedforward=64,
                 dropout=0.3, norm_first=True, batch_first=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                       dim_feedforward=dim_feedforward, dropout=dropout,
                                       activation="gelu", norm_first=norm_first,
                                       batch_first=batch_first),
            num_layers=num_layers)
        self.importance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

    def gate(self, x):
        """The `[B, 1, 192]` keypoint gate of each (unpadded) clip: Eq. 1 of the paper."""
        return self.importance_predictor(x.mean(dim=1, keepdim=True))

    def forward_with_gate(self, x):
        """`x [B, T, 192]` (one unpadded clip per row) -> `(logits [B, C], gate [B, 192])`."""
        batch_size, _, feat_dim = x.size()
        x = self.dropout_p(x)
        g = self.gate(x)
        x = self.positional_encoder(x * g)
        x = torch.cat([self.cls_token.expand(batch_size, 1, feat_dim), x], dim=1)
        x = self.encoder(x)
        return self.linear_class(x[:, 0, :]), g[:, 0, :]

    def forward(self, x):
        return self.forward_with_gate(x)[0]


def build_pocketsign(num_classes: int, **arch) -> PocketSign:
    """The paper's configuration (d_model 192, 4 heads, 3 layers, feed-forward 64, dropout 0.3) unless `arch`
    overrides it (`hidden_dim`, `num_heads`, `num_layers`, `dim_feedforward`)."""
    return PocketSign(num_classes=num_classes, **arch)


def load_state_dict(path, map_location="cpu"):
    """A released `model.pth` is a plain state_dict; a dict with `model_state_dict` is also accepted."""
    obj = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    return obj
