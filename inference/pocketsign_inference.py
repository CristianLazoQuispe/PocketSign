"""PocketSign inference: load released weights from the Hugging Face Hub and predict a sign from pose keypoints.

    from pocketsign_inference import PocketSignPredictor

    predictor = PocketSignPredictor.from_hub("LSP-132")          # the Table 2 model of that corpus
    result = predictor.predict(keypoints)                         # [T, 96, 2] or [T, 133, 2], coordinates in [0, 1]
    result["top_k"]        # [(gloss, probability), ...]
    result["gate_regions"] # mean gate weight of body / left hand / right hand / face for this clip

Keypoints are RTMPose whole-body points. A `[T, 133, 2]` array (COCO-WholeBody order, as rtmlib's `Wholebody`
returns) is mapped to the 96-point layout; pass `scores` `[T, 133]` to zero the hand points below 0.44, as the
LSP-132 files were built, and `width` / `height` when the coordinates are in pixels. The clip then goes through
the evaluation preprocessing of training (frame filters, centring), so the prediction is the one the paper's
evaluation would make.

Weights: Hugging Face model repository CristianLazoQuispe/PocketSign-models, files
`<corpus>/<model>/<run>/{model.pth, config.json, final_metrics.json}` listed in `MANIFEST.csv`
(columns path, sha256, size, corpus, model, seed, paper_table, paper_cell, metric_top1, source_path). `model.pth`
is a plain state_dict, loaded with `torch.load(weights_only=True)`. Requires torch, numpy, huggingface_hub and the
`pocketsign` package (`pip install -e ".[hf]"` from the repository root).
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

try:
    import pocketsign  # noqa: F401
except ImportError:  # running from a clone without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pocketsign.data import prepare_clip  # noqa: E402
from pocketsign.keypoints import coco133_to_96, gate_by_region, normalize_by_frame  # noqa: E402

HF_MODEL_REPO = "CristianLazoQuispe/PocketSign-models"
CORPORA = ("WLASL100", "MSASL100", "LSP-132", "LSA64")
LSP132_HAND_THRESHOLD = 0.44


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Union[str, Path]) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_run(rows: Sequence[Dict[str, str]], corpus: str, model: str = "pocketsign",
               run: Optional[str] = None) -> str:
    """Folder `<corpus>/<model>/<run>` of the requested weights. Without `run`, the run reported in Table 2."""
    weights = [r for r in rows if r["path"].endswith("/model.pth") and r["corpus"] == corpus and r["model"] == model]
    if run is not None:
        weights = [r for r in weights if r["path"].split("/")[2] == run]
    if not weights:
        raise LookupError(f"no {model} weights for {corpus}" + (f" run {run}" if run else "") + " in MANIFEST.csv")
    table2 = [r for r in weights if "Table 2" in r.get("paper_table", "")]
    chosen = (table2 or weights)[0]
    return chosen["path"].rsplit("/", 1)[0]


class PocketSignPredictor:
    """A trained PocketSign (or baseline) with its label set, ready to classify one clip."""

    def __init__(self, model, config: Dict, device: str = "cpu"):
        import torch

        self.torch = torch
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        id2label = config.get("id2label") or {}
        self.labels = [id2label[str(i)] for i in range(len(id2label))] if id2label else None

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_dir(cls, folder: Union[str, Path], device: str = "cpu") -> "PocketSignPredictor":
        """Load `model.pth` + `config.json` from a local folder (a downloaded `<corpus>/<model>/<run>`)."""
        import torch

        from pocketsign.models import build_model

        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        kw = dict(config["build_model"])
        name = kw.pop("name")
        model = build_model(name, **kw)
        state = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        return cls(model, config, device)

    @classmethod
    def from_hub(cls, corpus: str = "LSP-132", model: str = "pocketsign", run: Optional[str] = None,
                 repo_id: str = HF_MODEL_REPO, revision: Optional[str] = None, token: Union[str, bool, None] = None,
                 device: str = "cpu", verify: bool = True) -> "PocketSignPredictor":
        """Download the weights of `corpus` (default: the Table 2 PocketSign run) and load them.

        `token` is only needed while the repository is private (or set HF_TOKEN in the environment).
        """
        from huggingface_hub import hf_hub_download

        if corpus not in CORPORA:
            raise ValueError(f"corpus must be one of {CORPORA}")
        get = lambda name: Path(hf_hub_download(repo_id, name, revision=revision, token=token))  # noqa: E731
        rows = read_manifest(get("MANIFEST.csv"))
        prefix = select_run(rows, corpus, model, run)
        by_path = {r["path"]: r for r in rows}
        local = {}
        for fname in ("model.pth", "config.json"):
            p = get(f"{prefix}/{fname}")
            row = by_path.get(f"{prefix}/{fname}")
            if verify and row and row.get("sha256") and _sha256(p) != row["sha256"]:
                raise RuntimeError(f"{prefix}/{fname}: sha256 does not match MANIFEST.csv")
            local[fname] = p
        if local["model.pth"].parent != local["config.json"].parent:
            raise RuntimeError("model.pth and config.json resolved to different folders")
        return cls.from_dir(local["model.pth"].parent, device)

    # ------------------------------------------------------------- prediction
    @staticmethod
    def to_pose96(keypoints: np.ndarray, scores: Optional[np.ndarray] = None, width: Optional[float] = None,
                  height: Optional[float] = None, hand_threshold: float = LSP132_HAND_THRESHOLD) -> np.ndarray:
        """`[T, 133, 2]` (COCO-WholeBody) or `[T, 96, 2]` -> `[T, 96, 2]` with coordinates in [0, 1]."""
        kp = np.asarray(keypoints, dtype=np.float32)
        if kp.ndim != 3 or kp.shape[-1] != 2:
            raise ValueError(f"expected [T, K, 2] keypoints, got {kp.shape}")
        if kp.shape[1] == 133:
            kp = coco133_to_96(kp, scores, hand_threshold if scores is not None else None)
        elif kp.shape[1] != 96:
            raise ValueError(f"expected 96 or 133 keypoints per frame, got {kp.shape[1]}")
        if width and height:
            kp = normalize_by_frame(kp, width, height)
        return kp

    def predict(self, keypoints: np.ndarray, scores: Optional[np.ndarray] = None, width: Optional[float] = None,
                height: Optional[float] = None, top_k: int = 5, apply_filters: bool = True) -> Dict:
        torch = self.torch
        kp = self.to_pose96(keypoints, scores, width, height)
        x, mask = prepare_clip(kp, apply_filters=apply_filters)
        xt = torch.from_numpy(x)[None].to(self.device)
        mt = torch.from_numpy(mask)[None].to(self.device)
        with torch.no_grad():
            logits = self.model(xt, mt) if not self._graph else self.model(xt)
            probs = torch.softmax(logits.float(), -1)[0].cpu().numpy()
            gate = self.model.gate(xt, mt)[0, 0].cpu().numpy() if hasattr(self.model, "gate") else None
        if hasattr(self.model, "keypoint_attention_map"):
            self.model.keypoint_attention_map = None
        order = np.argsort(-probs)[:top_k]
        name = (lambda i: self.labels[i]) if self.labels else str
        return {
            "top_k": [(name(int(i)), float(probs[i])) for i in order],
            "probabilities": probs,
            "frames_used": int(len(x)),
            "gate": gate,
            "gate_regions": gate_by_region(gate) if gate is not None else None,
        }

    @property
    def _graph(self) -> bool:
        return self.config.get("build_model", {}).get("name") in ("gcn_bert", "pose_tgcn")


def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Predict the sign of one keypoint clip (.npy [T,96,2] or [T,133,2]).")
    p.add_argument("keypoints")
    p.add_argument("--corpus", default="LSP-132", choices=CORPORA)
    p.add_argument("--weights-dir", default=None, help="local <corpus>/<model>/<run> folder instead of the Hub")
    p.add_argument("--scores", default=None, help=".npy [T,133] RTMPose scores")
    p.add_argument("--width", type=float, default=None)
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--top-k", type=int, default=5)
    a = p.parse_args(argv)
    pred = (PocketSignPredictor.from_dir(a.weights_dir) if a.weights_dir else PocketSignPredictor.from_hub(a.corpus))
    out = pred.predict(np.load(a.keypoints), np.load(a.scores) if a.scores else None, a.width, a.height, a.top_k)
    for gloss, prob in out["top_k"]:
        print(f"{prob:6.3f}  {gloss}")
    if out["gate_regions"]:
        print("gate:", ", ".join(f"{k} {v:.3f}" for k, v in out["gate_regions"].items()))


if __name__ == "__main__":
    _main()
