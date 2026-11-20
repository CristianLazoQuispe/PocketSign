"""Model zoo: PocketSign, its gate ablations and the four baselines trained from scratch.

`build_model(name, num_classes, **hp)` builds any of them with the hyper-parameters the paper's
`--model_name` / argparse flags pass; `build_model_from_args(args)` is the training-code entry point
(the paper's `loaders.load_model.get_slr_model`). `base` (the argparse default) means PocketSign, as in the
original code.
"""

from .ablations import CLSOnlyPos, EncoderOnlyPos, EncoderOnlyPosAttmap
from .gcn_bert import GCN_BERT
from .pocketsign import PocketSign, SignERT
from .pose_tgcn import PoseTGCN
from .silt import SILT_paper
from .spoter import SPOTER_paper

# Models that read fixed 50-frame clips instead of padded variable-length batches.
GRAPH_MODELS = ("pose_tgcn", "gcn_bert")
MODEL_NAMES = (
    "signert",
    "pocketsign",
    "cls_only_pos",
    "encoder_only_pos",
    "encoder_only_pos_attmap",
    "spoter",
    "silt",
    "gcn_bert",
    "pose_tgcn",
)

__all__ = [
    "PocketSign",
    "SignERT",
    "CLSOnlyPos",
    "EncoderOnlyPos",
    "EncoderOnlyPosAttmap",
    "SPOTER_paper",
    "SILT_paper",
    "GCN_BERT",
    "PoseTGCN",
    "GRAPH_MODELS",
    "MODEL_NAMES",
    "build_model",
    "build_model_from_args",
    "count_parameters",
]


def build_model(
    name="signert",
    num_classes=100,
    hidden_dim=192,
    num_heads=4,
    num_layers_1=3,
    num_layers_2=3,
    dim_feedforward_encoder=64,
    dim_feedforward_decoder=64,
    dropout=0.3,
    legacy_pad_pooling=0,
    gate_mode="mlp",
):
    """Build a model exactly as the paper's training code does for `--model_name=name`."""
    if name not in MODEL_NAMES and name != "base":
        raise ValueError(f"unknown model {name!r}; known: {', '.join(MODEL_NAMES)}")
    mask_padding = not legacy_pad_pooling
    if name == "silt":
        return SILT_paper(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers_1=num_layers_1,
            num_layers_2=num_layers_2,
            dim_feedforward_encoder=dim_feedforward_encoder,
            dim_feedforward_decoder=dim_feedforward_decoder,
            dropout=dropout,
            norm_first=True,
        )
    if name == "spoter":
        return SPOTER_paper(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers_1=num_layers_1,
            num_layers_2=num_layers_2,
            dim_feedforward_encoder=dim_feedforward_encoder,
            dim_feedforward_decoder=dim_feedforward_decoder,
            dropout=dropout,
            norm_first=True,
            batch_first=True,
        )
    encoder_kw = dict(
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers_1,
        dim_feedforward=dim_feedforward_encoder,
        dropout=dropout,
        norm_first=True,
        batch_first=True,
    )
    if name == "encoder_only_pos":
        return EncoderOnlyPos(mask_padding=mask_padding, **encoder_kw)
    if name == "encoder_only_pos_attmap":
        return EncoderOnlyPosAttmap(mask_padding=mask_padding, **encoder_kw)
    if name == "cls_only_pos":
        return CLSOnlyPos(**encoder_kw)
    if name == "pose_tgcn":
        return PoseTGCN(
            num_class=num_classes, input_feature=100, hidden_feature=200, num_stage=20, p_dropout=dropout
        )
    if name == "gcn_bert":
        return GCN_BERT(num_classes=num_classes, hidden_features=2)
    return PocketSign(mask_padding=mask_padding, gate_mode=gate_mode, **encoder_kw)


def build_model_from_args(args):
    """The training-code entry point: returns `(model, args)` like the original `get_slr_model`."""
    if args.model_name in ("base", "pocketsign", ""):
        args.model_name = "signert"
    if args.model_name not in MODEL_NAMES:
        raise ValueError(f"unknown --model_name {args.model_name!r}; known: {', '.join(MODEL_NAMES)}")
    if args.model_name in GRAPH_MODELS:
        args.norm_first = 0
    model = build_model(
        args.model_name,
        num_classes=args.num_classes,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers_1=args.num_layers_1,
        num_layers_2=args.num_layers_2,
        dim_feedforward_encoder=args.dim_feedforward_encoder,
        dim_feedforward_decoder=args.dim_feedforward_decoder,
        dropout=args.dropout,
        legacy_pad_pooling=getattr(args, "legacy_pad_pooling", 0),
        gate_mode=getattr(args, "gate_mode", "mlp"),
    )
    args.script_run_model = f"{type(model).__name__}(num_classes={args.num_classes})"
    return model, args


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
