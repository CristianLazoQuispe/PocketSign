"""The other three cells of the gate ablation (Table 4) and the no-gate model of Table 5.

Copied from the paper's code (`Src/signert/models/others/`), behaviour unchanged:

| `--model_name`            | class                  | readout   | gate | paper                                   |
|---------------------------|------------------------|-----------|------|-----------------------------------------|
| `encoder_only_pos`        | `EncoderOnlyPos`       | mean-pool | no   | Table 4, mean-pooling, no gate          |
| `encoder_only_pos_attmap` | `EncoderOnlyPosAttmap` | mean-pool | yes  | Table 4, mean-pooling, gate             |
| `cls_only_pos`            | `CLSOnlyPos`           | CLS       | no   | Table 4 CLS no gate; Table 5 "Encoder only" |
| `signert` / `pocketsign`  | `PocketSign`           | CLS       | yes  | Table 4 CLS gate = PocketSign           |

All four use the same fixed sinusoidal positional encoding.
"""

import torch
import torch.nn as nn

from .layers import PositionalEncoding, masked_mean


def _encoder(hidden_dim, num_heads, num_layers, dim_feedforward, dropout, norm_first, batch_first):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            norm_first=norm_first,
            batch_first=batch_first,
        ),
        num_layers=num_layers,
    )


class EncoderOnlyPos(nn.Module):
    """PE + encoder + mean-pooling readout, no gate."""

    def __init__(self, num_classes, hidden_dim=192, num_heads=4, num_layers=3, dim_feedforward=64,
                 dropout=0.3, norm_first=True, batch_first=True, mask_padding=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_padding = mask_padding
        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.encoder = _encoder(hidden_dim, num_heads, num_layers, dim_feedforward, dropout, norm_first,
                                batch_first)
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        x = self.dropout_p(x)
        x = self.apply_positional_encoding(x)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        # Padded positions still produce encoder outputs; they stay out of the readout average.
        x = masked_mean(x, padding_mask if self.mask_padding else None)
        return self.linear_class(x)


class EncoderOnlyPosAttmap(nn.Module):
    """Gate + PE + encoder + mean-pooling readout."""

    def __init__(self, num_classes, hidden_dim=192, num_heads=4, num_layers=3, dim_feedforward=64,
                 dropout=0.3, norm_first=True, batch_first=True, mask_padding=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_padding = mask_padding
        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.encoder = _encoder(hidden_dim, num_heads, num_layers, dim_feedforward, dropout, norm_first,
                                batch_first)
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)
        self.importance_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.keypoint_attention_map = None

    def _log_keypoint_attention_map(self, keypoint_attention_map):
        with torch.no_grad():
            if self.keypoint_attention_map is not None:
                self.keypoint_attention_map = torch.max(
                    self.keypoint_attention_map, keypoint_attention_map.amax(dim=0, keepdim=True)
                )
            else:
                self.keypoint_attention_map = keypoint_attention_map.amax(dim=0, keepdim=True)

    def gate(self, x, padding_mask=None):
        pooled = masked_mean(x, padding_mask if self.mask_padding else None, keepdim=True)
        return self.importance_predictor(pooled)

    def apply_keypoint_attention_map(self, x, padding_mask=None):
        mask = self.gate(x, padding_mask)
        self._log_keypoint_attention_map(mask)
        return x * mask

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        x = self.dropout_p(x)
        x = self.apply_keypoint_attention_map(x, padding_mask)
        x = self.apply_positional_encoding(x)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = masked_mean(x, padding_mask if self.mask_padding else None)
        return self.linear_class(x)


class CLSOnlyPos(nn.Module):
    """PE + CLS token + encoder, no gate: PocketSign with the gate removed."""

    def __init__(self, num_classes, hidden_dim=192, num_heads=4, num_layers=3, dim_feedforward=64,
                 dropout=0.3, norm_first=True, batch_first=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.encoder = _encoder(hidden_dim, num_heads, num_layers, dim_feedforward, dropout, norm_first,
                                batch_first)
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, feat_dim = x.size()
        x = self.dropout_p(x)
        x = self.apply_positional_encoding(x)
        cls_tokens = self.cls_token.expand(batch_size, 1, feat_dim)
        x = torch.cat([cls_tokens, x], dim=1)
        if padding_mask is not None:
            cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.linear_class(x[:, 0, :])
