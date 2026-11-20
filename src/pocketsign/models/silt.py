"""SiLT* baseline (Luna-Jimenez et al., ICMI 2023): SPOTER with a learned input-importance vector.

Copied from the paper's code (`Src/signert/models/others/silt.py`, class `SILT_paper`), behaviour unchanged.
`self.pos` is unused in `forward` but kept: it is part of the released checkpoints and of the parameter count.
"""

import torch
import torch.nn as nn

from .layers import SPOTERTransformerDecoderLayer, clones


class SILT_paper(nn.Module):
    """
    Implementation of the SPOTER (Sign POse-based TransformER) architecture for sign language recognition from sequence
    of skeletal data.
    """

    def __init__(
        self,
        num_classes,
        hidden_dim=108,
        num_heads=9,
        num_layers_1=6,
        num_layers_2=6,
        dim_feedforward_encoder=64,
        dim_feedforward_decoder=256,
        dropout=0.3,
        norm_first=False,
        batch_first=True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.pos = nn.Parameter(torch.rand(1, 1, hidden_dim))
        self.class_query = nn.Parameter(torch.rand(1, 1, hidden_dim))
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=num_heads,
            num_encoder_layers=num_layers_1,
            num_decoder_layers=num_layers_2,
            dim_feedforward=dim_feedforward_encoder,
            dropout=dropout,
            norm_first=norm_first,
            batch_first=batch_first,
        )

        self.linear_class = nn.Linear(hidden_dim, num_classes)
        self.importance_points = nn.Parameter(
            torch.ones(1, 1, hidden_dim)
        )  # before it was called self.pos > careful when trying to load them

        custom_decoder_layer = SPOTERTransformerDecoderLayer(
            self.transformer.d_model,
            self.transformer.nhead,
            dim_feedforward_decoder,
            dropout=dropout,
            activation="relu",
            batch_first=batch_first,
        )

        self.transformer.decoder.layers = clones(
            custom_decoder_layer, self.transformer.decoder.num_layers
        )

    def forward(self, inputs, padding_mask=None):
        batch_size, seq_len, feat_dim = inputs.size()
        class_query = self.class_query.expand(batch_size, -1, -1)
        explainabInputsEnc = inputs * self.importance_points
        h = self.transformer(
            src=explainabInputsEnc, tgt=class_query, src_key_padding_mask=padding_mask
        )

        res = self.linear_class(h).squeeze(1)
        return res

