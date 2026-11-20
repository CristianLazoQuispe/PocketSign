"""PocketSign: keypoint gate + sinusoidal positional encoding + CLS token + 3-layer pre-norm encoder.

Copied from the paper's code (`Src/signert/models/signert.py`, class `SignERT`); the parameter names
(`importance_predictor` for the gate, `linear_class` for the head) are kept so the released checkpoints
load with `strict=True`.

    x [B, T, 192] -> Dropout(0.1) -> gate: x * sigmoid(W2 relu(W1 mean_t(x)))
      -> sinusoidal PE -> [CLS; x] -> TransformerEncoder (3 layers, 4 heads, FF 64, GELU, pre-norm)
      -> CLS output -> Linear(192, C)

With 100 classes the model has 615,076 parameters: 521,472 encoder, 74,112 gate, 192 CLS, 193 * C head.
"""

import torch
import torch.nn as nn

from .layers import PositionalEncoding, masked_mean


class PocketSign(nn.Module):
    def __init__(
        self,
        num_classes,
        hidden_dim=192,
        num_heads=4,
        num_layers=3,
        dim_feedforward=64,
        dropout=0.3,
        norm_first=True,
        batch_first=True,
        mask_padding=True,
        gate_mode="mlp",
    ):
        super().__init__()
        if gate_mode not in ("mlp", "static"):
            raise ValueError(f"gate_mode must be 'mlp' or 'static', got {gate_mode!r}")
        self.hidden_dim = hidden_dim
        # "mlp": the per-clip gate of the paper. "static": one learned vector shared by every clip
        # (the SiLT-style control of Section 4.2.2).
        self.gate_mode = gate_mode
        if gate_mode == "static":
            self.gate_vector = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        # mask_padding=False restores the pre-fix behaviour, where the gate also averaged padded frames.
        self.mask_padding = mask_padding

        self.positional_encoder = PositionalEncoding(hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.encoder = nn.TransformerEncoder(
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
        if gate_mode == "mlp":
            self.importance_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.dropout_p = nn.Dropout(0.1)
        # Running max of the gate over everything seen (no_grad); used only for visualisation.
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
        """The `[B, 1, 192]` keypoint gate of each clip (Eq. 1)."""
        if self.gate_mode == "static":
            return torch.sigmoid(self.gate_vector).expand(x.size(0), 1, -1)
        pooled = masked_mean(x, padding_mask if self.mask_padding else None, keepdim=True)
        return self.importance_predictor(pooled)

    def apply_keypoint_attention_map(self, x, padding_mask=None):
        mask = self.gate(x, padding_mask)
        self._log_keypoint_attention_map(mask)
        return x * mask

    def apply_positional_encoding(self, x):
        return self.positional_encoder(x)

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, feat_dim = x.size()
        x = self.dropout_p(x)
        # padding_mask is still the pre-CLS one here, which is what the gate needs.
        x = self.apply_keypoint_attention_map(x, padding_mask)
        x = self.apply_positional_encoding(x)

        cls_tokens = self.cls_token.expand(batch_size, 1, feat_dim)
        x = torch.cat([cls_tokens, x], dim=1)
        if padding_mask is not None:
            cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_padding, padding_mask], dim=1)

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.linear_class(x[:, 0, :])


# The model's code name in the paper's training code and in the checkpoints' run names.
SignERT = PocketSign
