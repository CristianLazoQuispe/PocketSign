"""Shared helpers of the evaluation scripts: build a model from a run folder, single-input wrapper."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

ARCH_SUFFIX = re.compile(r"-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)$")
ARCH_KEYS = ("hidden_dim", "num_heads", "num_layers_1", "num_layers_2", "dim_feedforward_encoder",
             "dim_feedforward_decoder")
# released weights, the paper's checkpoint rule, and the earlier code version's best-accuracy checkpoint
CHECKPOINT_NAMES = ("model.pth", "checkpoint_best_loss_model_meanw.pth", "checkpoint_best_model.pth")


def run_config(run_dir):
    """Hyper-parameters of a run folder: config.json if present, else the architecture suffix of the name."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").is_file() else {}
    if "build_model" in cfg:  # released config.json
        bm = dict(cfg["build_model"])
        cfg = {**cfg, **bm, "model_name": bm.pop("name")}
        if cfg.get("id2label") and not cfg.get("num_classes"):
            cfg["num_classes"] = len(cfg["id2label"])
    m = ARCH_SUFFIX.search(run_dir.name)
    if m:
        for k, v in zip(ARCH_KEYS, m.groups()):
            cfg.setdefault(k, int(v))
    if "num_classes" not in cfg and (run_dir / "dict_labels_dataset.json").is_file():
        cfg["num_classes"] = len(json.loads((run_dir / "dict_labels_dataset.json").read_text()))
    return cfg


def load_run_model(run_dir, model_name=None, trusted=False, weights=True):
    """(model in eval mode, config) for a run folder (training or released layout)."""
    from pocketsign.checkpoint import adapt_state_dict, load_state_dict
    from pocketsign.models import build_model

    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    name = model_name or cfg.get("model_name", "signert")
    kw = {k: cfg[k] for k in ARCH_KEYS if k in cfg}
    if "gate_mode" in cfg:
        kw["gate_mode"] = cfg["gate_mode"]
    model = build_model(name, num_classes=int(cfg.get("num_classes", 100)), **kw)
    if weights:
        ckpt = next(run_dir / n for n in CHECKPOINT_NAMES if (run_dir / n).is_file())
        model.load_state_dict(adapt_state_dict(model, load_state_dict(ckpt, trusted=trusted)), strict=True)
    if hasattr(model, "keypoint_attention_map"):
        model.keypoint_attention_map = None
    return model.eval(), dict(cfg, model_name=name)


def single_input(model, graph):
    """`forward(x)` wrapper used for timing and ONNX export (the transformers take `(x, None)`)."""
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, x):
            return self.m(x) if graph else self.m(x, None)

    return Wrap().eval()
