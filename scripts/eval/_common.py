"""Shared helpers of the evaluation scripts: read a run folder, build its model, single-input wrapper.

A run folder is either a training folder written by `scripts/train.py` (`<run hash>-192-4-3-3-64-64/` with a
flat `config.json` of the training flags) or a released folder `<corpus>/<model>/<run>/` of the model
repository, whose `config.json` gives the architecture under `build_model` (or, for the `legacy_*` runs of the
earlier code version, under `architecture` with the model in `code_model_name`) and the class names in
`id2label`.
"""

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
# Released runs of the earlier code version, whose pooling averaged padded frames (`--legacy_pad_pooling=1`).
LEGACY_RUN_PREFIX = "legacy_"


def run_config(run_dir):
    """Flat hyper-parameters of a run folder (training or released layout).

    Keys follow the training flags (`model_name`, `num_classes`, `hidden_dim`, ...). The architecture falls back
    to the `-192-4-3-3-64-64` suffix of a training folder's name, `num_classes` to the label files, and
    `legacy_pad_pooling` is 1 for the `legacy_*` runs unless their config says otherwise.
    """
    run_dir = Path(run_dir)
    raw = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").is_file() else {}
    build = dict(raw.get("build_model") or {})
    cfg = {**(raw.get("training") or {}), **raw, **(raw.get("architecture") or {}), **build}
    for nested in ("training", "architecture", "build_model", "name"):
        cfg.pop(nested, None)
    if build.get("name"):
        cfg["model_name"] = build["name"]
    elif raw.get("code_model_name"):
        cfg["model_name"] = raw["code_model_name"]
    m = ARCH_SUFFIX.search(run_dir.name)
    if m:
        for k, v in zip(ARCH_KEYS, m.groups()):
            cfg.setdefault(k, int(v))
    if not cfg.get("num_classes"):
        if cfg.get("id2label"):
            cfg["num_classes"] = len(cfg["id2label"])
        elif (run_dir / "dict_labels_dataset.json").is_file():
            cfg["num_classes"] = len(json.loads((run_dir / "dict_labels_dataset.json").read_text()))
    if "legacy_pad_pooling" not in cfg:
        run_name = str(raw.get("run") or run_dir.name)
        cfg["legacy_pad_pooling"] = int(run_name.startswith(LEGACY_RUN_PREFIX))
    return cfg


def find_checkpoint(run_dir):
    """The weights file of a run folder (the first of `CHECKPOINT_NAMES` present)."""
    run_dir = Path(run_dir)
    ckpt = next((run_dir / n for n in CHECKPOINT_NAMES if (run_dir / n).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError(f"no {' / '.join(CHECKPOINT_NAMES)} in {run_dir}")
    return ckpt


def load_weights(model, ckpt, trusted=False):
    """Load `ckpt` into `model` (strict), accepting the earlier code version's 1,000-row positional table."""
    from pocketsign.checkpoint import adapt_state_dict, load_state_dict

    model.load_state_dict(adapt_state_dict(model, load_state_dict(ckpt, trusted=trusted)), strict=True)
    return model


def load_run_model(run_dir, model_name=None, trusted=False, weights=True):
    """(model in eval mode, config) for a run folder (training or released layout)."""
    from pocketsign.models import build_model

    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    name = model_name or cfg.get("model_name", "signert")
    kw = {k: cfg[k] for k in ARCH_KEYS if k in cfg}
    if "gate_mode" in cfg:
        kw["gate_mode"] = cfg["gate_mode"]
    kw["legacy_pad_pooling"] = int(cfg.get("legacy_pad_pooling", 0))
    model = build_model(name, num_classes=int(cfg.get("num_classes", 100)), **kw)
    if weights:
        load_weights(model, find_checkpoint(run_dir), trusted=trusted)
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
