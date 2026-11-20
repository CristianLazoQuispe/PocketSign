"""PocketSign inference: load released weights from the Hugging Face Hub and predict a sign from pose keypoints.

    from pocketsign_inference import PocketSignPredictor

    predictor = PocketSignPredictor.from_hub("LSP-132")          # the Table 2 model of that corpus
    result = predictor.predict_video("sign.mp4")                  # needs rtmlib, onnxruntime, opencv-python
    result = predictor.predict(keypoints)                         # [T, 96, 2] in [0, 1], or [T, 133, 2]
    result["top_k"]        # [(gloss, probability), ...]
    result["gate_regions"] # mean gate weight of body / left hand / right hand / face for this clip

Each corpus was extracted with its own pipeline, and video input reproduces it (`hf/space/pose96.py`, shared with
the demo):

* WLASL100, MSASL100, LSA64 (`wholebodypose`): rtmlib `Wholebody(mode='performance')` (YOLOX-m + RTMW-x
  384x288) on RGB frames, first detected person, limb-chain filter and score threshold 2.5 (points below it set
  to (0, 0)), coordinates divided by frame width / height, chest = mean of COCO points 5 and 6.
* LSP-132 (`unisign`): Uni-Sign's extraction, rtmlib `Wholebody(mode='lightweight')` on BGR frames, first
  detected person, only hand points scoring below 0.44 set to (0, 0), then the same normalisation and chest.

A `[T, 133, 2]` array (COCO-WholeBody order, as rtmlib returns it) with its `scores` `[T, 133]` goes through the
same per-corpus thresholding; pass `width` / `height` when the coordinates are in pixels. Without `scores` the
133 points are only remapped, so they must already be thresholded. A `[T, 96, 2]` clip is used as given. The
clip then goes through the evaluation preprocessing of training (frame filters, centring), so the prediction is
the one the paper's evaluation would make.

Supported models: PocketSign, its ablations and controls, SPOTER, SILT, GCN-BERT and Pose-TGCN. The graph
models (GCN-BERT, Pose-TGCN) read 50 frames: shorter clips are zero-padded and longer ones centre-cropped
(evaluation crops at random, so a long clip can score differently from the paper's run). The Uni-Sign
fine-tunes (`unisign_csl`) release no weights and are not supported.

Weights: Hugging Face model repository CristianLazoQuispe/PocketSign-models, files
`<corpus>/<model>/<run>/{model.pth, config.json, final_metrics.json}` listed in `MANIFEST.csv`
(columns path, sha256, size, corpus, model, seed, paper_table, paper_cell, metric_top1, source_path). `model.pth`
is a plain state_dict, loaded with `torch.load(weights_only=True)`. Requires torch, numpy, huggingface_hub and the
`pocketsign` package (`pip install -e ".[hf]"` from the repository root).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    import pocketsign  # noqa: F401
except ImportError:  # running from a clone without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from pocketsign.data.preprocess import filter_clip, prepare_clip  # noqa: E402
from pocketsign.keypoints import gate_by_region, normalize_by_frame  # noqa: E402

HF_MODEL_REPO = "CristianLazoQuispe/PocketSign-models"
CORPORA = ("WLASL100", "MSASL100", "LSP-132", "LSA64")
# Keypoint extraction pipeline each corpus was built with, and the rtmlib mode of that pipeline.
PIPELINES = {"WLASL100": "wholebodypose", "MSASL100": "wholebodypose", "LSA64": "wholebodypose",
             "LSP-132": "unisign"}
POSE_MODES = {"wholebodypose": "performance", "unisign": "lightweight"}
GRAPH_MODELS = ("gcn_bert", "pose_tgcn")
GRAPH_CLIP_LEN = 50
ARCH_KEYS = ("hidden_dim", "num_heads", "num_layers_1", "num_layers_2", "dim_feedforward_encoder",
             "dim_feedforward_decoder", "gate_mode")
SPACE_POSE96 = ROOT / "hf" / "space" / "pose96.py"


def _load_pose96():
    """The demo's extraction module `hf/space/pose96.py`, the single implementation of both pipelines."""
    name = "pocketsign_space_pose96"
    if name in sys.modules:
        return sys.modules[name]
    if not SPACE_POSE96.is_file():
        raise FileNotFoundError(f"{SPACE_POSE96} not found; it holds the keypoint extraction of the corpora")
    spec = importlib.util.spec_from_file_location(name, SPACE_POSE96)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pose96 = _load_pose96()
LSP132_HAND_THRESHOLD = pose96.UNISIGN_HAND_THR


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


def model_spec(config: Dict, folder: Union[str, Path, None] = None) -> Tuple[str, Dict]:
    """(model name, `build_model` keyword arguments) of a released `config.json`.

    Uses `build_model`, else `code_model_name` + `architecture` (the `legacy_*` runs, whose pooling also
    averages padded frames).
    """
    build = dict(config.get("build_model") or {})
    if build:
        name = build.pop("name")
    elif config.get("code_model_name"):
        name = config["code_model_name"]
        build = {k: v for k, v in (config.get("architecture") or {}).items() if k in ARCH_KEYS}
    else:
        raise ValueError(f"config.json of {config.get('corpus')}/{config.get('model')} names no model "
                         "(build_model or code_model_name); it has no released weights")
    if not build.get("num_classes"):
        id2label = config.get("id2label") or {}
        labels_file = Path(folder) / "dict_labels_dataset.json" if folder else None
        if id2label:
            build["num_classes"] = len(id2label)
        elif labels_file and labels_file.is_file():
            build["num_classes"] = len(json.loads(labels_file.read_text(encoding="utf-8")))
        else:
            raise ValueError("config.json gives no num_classes and no id2label")
    if "legacy_pad_pooling" not in build:
        run = str(config.get("run") or (Path(folder).name if folder else ""))
        build["legacy_pad_pooling"] = int(config.get("legacy_pad_pooling", run.startswith("legacy_")))
    return name, build


def pose_to_96(keypoints: np.ndarray, scores: Optional[np.ndarray] = None, width: Optional[float] = None,
               height: Optional[float] = None, pipeline: Optional[str] = None,
               kpt_thr: Optional[float] = None) -> np.ndarray:
    """`[T, 133, 2]` (COCO-WholeBody) or `[T, 96, 2]` -> `[T, 96, 2]` with coordinates in [0, 1].

    With `scores` `[T, 133]`, the 133 points are thresholded as `pipeline` ('wholebodypose' or 'unisign') did;
    `kpt_thr` overrides the WholeBodyPose threshold (2.5, the one of rtmlib mode 'performance').
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[-1] != 2:
        raise ValueError(f"expected [T, K, 2] keypoints, got {kp.shape}")
    if kp.shape[1] == 96:
        if scores is not None:
            raise ValueError("scores apply to [T, 133, 2] keypoints only")
        return normalize_by_frame(kp, width, height).astype(np.float64) if width and height else kp
    if kp.shape[1] != 133:
        raise ValueError(f"expected 96 or 133 keypoints per frame, got {kp.shape[1]}")
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        if sc.shape != kp.shape[:2]:
            raise ValueError(f"expected scores of shape {kp.shape[:2]}, got {sc.shape}")
        if pipeline == "wholebodypose":
            thr = pose96.KPT_THR_BY_MODE["performance"] if kpt_thr is None else kpt_thr
            kp = np.stack([pose96.threshold_wholebody(k, s, thr) for k, s in zip(kp, sc)])
        elif pipeline == "unisign":
            kp = kp.copy()
            hand_ids = [pose96.COCO_INDEX_96[j] for j in pose96.HAND_POS]
            hands = kp[:, hand_ids]
            hands[sc[:, hand_ids] < pose96.UNISIGN_HAND_THR] = 0
            kp[:, hand_ids] = hands
        else:
            raise ValueError("thresholding scores needs pipeline='wholebodypose' or 'unisign'")
    if width and height:
        kp = kp / np.array([width, height], dtype=np.float64)
    return pose96.coco_to_96(kp)


def build_pose_model(pipeline: str, mode: Optional[str] = None, device: str = "cpu"):
    """rtmlib `Wholebody` of `pipeline` (mode 'performance' or 'lightweight' unless `mode` overrides it)."""
    from rtmlib import Wholebody

    return Wholebody(mode=mode or POSE_MODES[pipeline], backend="onnxruntime", device=device, to_openpose=False)


def extract_video(video: Union[str, Path], corpus: str, mode: Optional[str] = None, device: str = "cpu",
                  pose_model=None, max_frames: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
    """Video -> (`[T, 96, 2]` in [0, 1], meta) with the extraction pipeline `corpus` was built with.

    `mode` other than the pipeline's own ('performance' / 'lightweight') runs faster but only approximates
    the training keypoints.
    """
    if corpus not in PIPELINES:
        raise ValueError(f"corpus must be one of {CORPORA}")
    pipeline = PIPELINES[corpus]
    mode = mode or POSE_MODES[pipeline]
    model = pose_model if pose_model is not None else build_pose_model(pipeline, mode, device)
    return pose96.estimate_video(video, pipeline, model, mode, max_frames=max_frames)


def fit_graph_clip(x: np.ndarray, length: int = GRAPH_CLIP_LEN) -> np.ndarray:
    """`[T, 192]` -> `[length, 192]`: zero padding of a shorter clip, centre crop of a longer one."""
    if len(x) >= length:
        start = (len(x) - length) // 2
        return x[start:start + length]
    out = np.zeros((length, x.shape[1]), dtype=x.dtype)
    out[:len(x)] = x
    return out


def model_input(points96: np.ndarray, graph: bool = False, apply_filters: bool = True):
    """`[T, 96, 2]` in [0, 1] -> (`[T', 192]` float32 input, `[T']` bool padding mask), as evaluation builds them."""
    if not graph:
        return prepare_clip(points96, apply_filters=apply_filters)
    kp = np.asarray(points96, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1:] != (96, 2) or len(kp) == 0:
        raise ValueError(f"expected a non-empty [T, 96, 2] clip, got {kp.shape}")
    if apply_filters:
        kp = filter_clip(kp)
    x = fit_graph_clip((kp - 0.5).reshape(len(kp), -1).astype(np.float32))
    mask = (x == 0).all(axis=1)
    if mask.all():
        mask[0] = False
    return x, mask


class PocketSignPredictor:
    """A trained PocketSign or baseline with its label set, ready to classify one clip."""

    def __init__(self, model, config: Dict, device: str = "cpu", model_name: Optional[str] = None):
        import torch

        self.torch = torch
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.model_name = model_name or model_spec(config)[0]
        self.corpus = config.get("corpus")
        self.pipeline = PIPELINES.get(self.corpus)
        id2label = config.get("id2label") or {}
        self.labels = [id2label[str(i)] for i in range(len(id2label))] if id2label else None

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_dir(cls, folder: Union[str, Path], device: str = "cpu") -> "PocketSignPredictor":
        """Load `model.pth` + `config.json` from a local folder (a downloaded `<corpus>/<model>/<run>`)."""
        from pocketsign.checkpoint import adapt_state_dict, load_state_dict
        from pocketsign.models import build_model

        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        name, kw = model_spec(config, folder)
        model = build_model(name, **kw)
        state = load_state_dict(folder / "model.pth")
        model.load_state_dict(adapt_state_dict(model, state), strict=True)
        return cls(model, config, device, name)

    @classmethod
    def from_hub(cls, corpus: str = "LSP-132", model: str = "pocketsign", run: Optional[str] = None,
                 repo_id: str = HF_MODEL_REPO, revision: Optional[str] = None, token: Union[str, bool, None] = None,
                 device: str = "cpu", verify: bool = True) -> "PocketSignPredictor":
        """Download the weights of `corpus` (default: the Table 2 PocketSign run) and load them.

        `token` is needed only for a private repository (or set HF_TOKEN in the environment).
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
    def to_pose96(self, keypoints: np.ndarray, scores: Optional[np.ndarray] = None, width: Optional[float] = None,
                  height: Optional[float] = None, kpt_thr: Optional[float] = None) -> np.ndarray:
        """`pose_to_96` with the extraction pipeline of this model's corpus."""
        return pose_to_96(keypoints, scores, width, height, self.pipeline, kpt_thr)

    def predict(self, keypoints: np.ndarray, scores: Optional[np.ndarray] = None, width: Optional[float] = None,
                height: Optional[float] = None, top_k: int = 5, apply_filters: bool = True,
                kpt_thr: Optional[float] = None) -> Dict:
        torch = self.torch
        kp = self.to_pose96(keypoints, scores, width, height, kpt_thr)
        x, mask = model_input(kp, graph=self._graph, apply_filters=apply_filters)
        xt = torch.from_numpy(x)[None].to(self.device)
        mt = torch.from_numpy(mask)[None].to(self.device)
        with torch.no_grad():
            logits = self.model(xt, mt)
            probs = torch.softmax(logits.float(), -1)[0].cpu().numpy()
            gate = self.model.gate(xt, mt)[0, 0].cpu().numpy() if hasattr(self.model, "gate") else None
        if hasattr(self.model, "keypoint_attention_map"):
            self.model.keypoint_attention_map = None
        order = np.argsort(-probs)[:top_k]
        name = (lambda i: self.labels[i]) if self.labels else str
        return {
            "top_k": [(name(int(i)), float(probs[i])) for i in order],
            "probabilities": probs,
            "frames_used": int((~mask).sum()),
            "gate": gate,
            "gate_regions": gate_by_region(gate) if gate is not None else None,
        }

    def predict_video(self, video: Union[str, Path], mode: Optional[str] = None, top_k: int = 5,
                      pose_model=None, device: str = "cpu") -> Dict:
        """Video file -> keypoints with this corpus's extraction pipeline -> prediction (adds `video_meta`)."""
        if self.pipeline is None:
            raise ValueError(f"unknown corpus {self.corpus!r} in config.json; use extract_video(..., corpus=)")
        points96, meta = extract_video(video, self.corpus, mode, device, pose_model)
        out = self.predict(points96, top_k=top_k)
        out["video_meta"] = meta
        return out

    @property
    def _graph(self) -> bool:
        return self.model_name in GRAPH_MODELS


def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Predict the sign of one keypoint clip (.npy [T,96,2] or [T,133,2]).")
    p.add_argument("keypoints")
    p.add_argument("--corpus", default="LSP-132", choices=CORPORA)
    p.add_argument("--model", default="pocketsign", help="model folder of the Hub repository, e.g. gcn_bert")
    p.add_argument("--weights-dir", default=None, help="local <corpus>/<model>/<run> folder instead of the Hub")
    p.add_argument("--scores", default=None, help=".npy [T,133] RTMPose scores")
    p.add_argument("--width", type=float, default=None)
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--top-k", type=int, default=5)
    a = p.parse_args(argv)
    pred = (PocketSignPredictor.from_dir(a.weights_dir) if a.weights_dir
            else PocketSignPredictor.from_hub(a.corpus, a.model))
    out = pred.predict(np.load(a.keypoints), np.load(a.scores) if a.scores else None, a.width, a.height, a.top_k)
    for gloss, prob in out["top_k"]:
        print(f"{prob:6.3f}  {gloss}")
    if out["gate_regions"]:
        print("gate:", ", ".join(f"{k} {v:.3f}" for k, v in out["gate_regions"].items()))


if __name__ == "__main__":
    _main()
