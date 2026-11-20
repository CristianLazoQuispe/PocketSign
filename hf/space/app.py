"""PocketSign demo: a sign video -> RTMPose whole-body keypoints -> 96 keypoints -> PocketSign ->
top-5 signs and the keypoint gate drawn on the skeleton.

Paper: "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages" (VISAPP 2027, under review). Code: https://github.com/CristianLazoQuispe/PocketSign
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pose96

HERE = Path(__file__).resolve().parent
MODELS_REPO = "CristianLazoQuispe/PocketSign-models"

# The checkpoint each corpus uses, as a path inside MODELS_REPO: the Table 2 ("best run") PocketSign model
# of each corpus (configs/paper_runs.yaml of the code repository). On the released test sets, this Space's
# own preprocessing + model code gives exactly the Table 2 numbers (top-1 / top-5):
#   WLASL100 79.46 / 94.96, MSASL100 77.94 / 91.02, LSA64 99.69 / 100.00, LSP-132 81.28 / 86.91.
# If a pinned path is missing from MANIFEST.csv, the Table 2 row of MANIFEST.csv is used instead.
CHECKPOINTS: dict[str, str] = {
    "WLASL100": "WLASL100/pocketsign/v2_wlasl100_bucket_s380/model.pth",  # seed 380
    "MSASL100": "MSASL100/pocketsign/v2_msasl100_bucket/model.pth",  # seed 379
    "LSA64": "LSA64/pocketsign/fo_lsa64_pocket_s382/model.pth",  # seed 382
    "LSP-132": "LSP-132/pocketsign/fo_p132_pocket_s381/model.pth",  # seed 381
}
MAIN_TABLE = "Table 2"

CORPORA = {
    "WLASL100": {"language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose"},
    "MSASL100": {"language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose"},
    "LSA64": {"language": "Argentinian Sign Language (LSA), 64 signs", "pipeline": "wholebodypose"},
    "LSP-132": {"language": "Peruvian Sign Language (LSP), 132 signs", "pipeline": "unisign"},
}
DEFAULT_CORPUS = "WLASL100"
# 'performance' is the extractor WLASL100 / MSASL100 / LSA64 were trained on (reproduces their keypoints to ~1e-8);
# 'lightweight' is faster but approximate. LSP-132 always uses lightweight (Uni-Sign's extraction).
POSE_MODES = ["performance", "balanced", "lightweight"]
MAX_VIDEO_FRAMES = 240
MAX_FRAMES_PERFORMANCE = 150

# For local runs: a local copy of the models repo (same layout) instead of the Hub.
LOCAL_CKPT_DIR = os.environ.get("PS_CKPT_DIR") or None
# Read access to the models repo while it is private (a Space secret); unset = anonymous access.
HF_TOKEN = os.environ.get("HF_TOKEN") or None

REGION_COLOURS = {"body": "#8a8a85", "non-dominant (left) hand": "#d0592a",
                  "dominant (right) hand": "#2f6fb0", "face": "#1f9d6e"}


# --- checkpoints ----------------------------------------------------------------------------------------

def _download(filename: str) -> str:
    if LOCAL_CKPT_DIR:
        p = Path(LOCAL_CKPT_DIR) / filename
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found (PS_CKPT_DIR={LOCAL_CKPT_DIR})")
        return str(p)
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(MODELS_REPO, filename, token=HF_TOKEN)
    except Exception as e:
        hint = "" if HF_TOKEN else " (if the repository is still private, set an HF_TOKEN secret with read access)"
        raise RuntimeError(f"could not download {MODELS_REPO}/{filename}{hint}: {e}") from e


@lru_cache(maxsize=1)
def manifest_rows() -> list[dict]:
    with open(_download("MANIFEST.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checkpoint_row(corpus: str) -> dict:
    """The MANIFEST.csv row of the model.pth that `corpus` uses (pinned in CHECKPOINTS, else Table 2)."""
    rows = [r for r in manifest_rows()
            if r.get("corpus") == corpus and r.get("model", "").lower() == "pocketsign"
            and r.get("path", "").endswith("/model.pth")]
    pinned = [r for r in rows if r["path"] == CHECKPOINTS.get(corpus)]
    if pinned:
        return pinned[0]
    main = [r for r in rows if MAIN_TABLE in r.get("paper_table", "")]
    if not main:
        raise LookupError(f"no {MAIN_TABLE} PocketSign model.pth for {corpus} in {MODELS_REPO}/MANIFEST.csv")
    print(f"[PocketSign] {CHECKPOINTS.get(corpus)} is not in MANIFEST.csv; using {main[0]['path']}", flush=True)
    return main[0]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vocab(corpus: str) -> list[str]:
    return json.loads((HERE / "labels" / f"{corpus}.json").read_text(encoding="utf-8"))["glosses"]


@lru_cache(maxsize=len(CORPORA))
def load_model(corpus: str):
    import torch
    from pocketsign_model import build_pocketsign, load_state_dict

    vocab = load_vocab(corpus)
    row = checkpoint_row(corpus)
    local = _download(row["path"])
    if row.get("sha256") and _sha256(local) != row["sha256"]:
        raise RuntimeError(f"{row['path']}: sha256 does not match MANIFEST.csv")
    # The run's config.json carries the class order the model was trained with; it must match labels/.
    cfg = json.loads(Path(_download(row["path"].rsplit("/", 1)[0] + "/config.json")).read_text(encoding="utf-8"))
    id2label = cfg.get("id2label") or {}
    if id2label and [id2label[str(i)] for i in range(len(id2label))] != vocab:
        raise ValueError(f"labels/{corpus}.json differs from the id2label of {row['path']}")
    state = load_state_dict(local)
    n_cls = state["linear_class.weight"].shape[0]
    if n_cls != len(vocab):
        raise ValueError(f"{row['path']}: {n_cls} classes, but labels/{corpus}.json has {len(vocab)} glosses")
    model = build_pocketsign(n_cls)
    model.load_state_dict(state, strict=True)
    model.eval()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    print(f"[PocketSign] {corpus}: {MODELS_REPO}/{row['path']} ({n_cls} classes, seed {row.get('seed')}, "
          f"{row.get('paper_table')})", flush=True)
    return model, vocab, row


@lru_cache(maxsize=len(POSE_MODES))
def load_pose_model(mode: str):
    from rtmlib import Wholebody
    return Wholebody(mode=mode, backend="onnxruntime", device="cpu", to_openpose=False)


# --- drawing --------------------------------------------------------------------------------------------

def keypoint_gate(gate192: np.ndarray) -> np.ndarray:
    """`[192] -> [96]`: the mean of each keypoint's x and y gate weights."""
    return np.asarray(gate192, dtype=np.float64).reshape(96, 2).mean(axis=1)


def region_means(gate96: np.ndarray) -> dict[str, float]:
    return {r: float(gate96[idx].mean()) for r, idx in pose96.REGIONS.items()}


def mean_pose(points96: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Mean position of every keypoint over the frames the model read, ignoring undetected (0, 0)."""
    seq = np.asarray(points96, dtype=np.float64)[kept]
    valid = ~np.all(seq == 0, axis=-1)
    cnt = valid.sum(0)
    out = (seq * valid[..., None]).sum(0) / np.maximum(cnt, 1)[:, None]
    out[cnt == 0] = np.nan
    return out


def draw_gate(pose: np.ndarray, gate96: np.ndarray, title: str) -> np.ndarray:
    """The gate on the mean skeleton plus the per-region means, as an RGB image `[H, W, 3]` uint8."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    region_of = np.empty(96, dtype=object)
    for r, idx in pose96.REGIONS.items():
        region_of[idx] = r
    regions = region_means(gate96)

    fig = plt.figure(figsize=(8.6, 5.6), dpi=110)
    try:
        ax = fig.add_axes([0.02, 0.06, 0.56, 0.84])
        for i, j in pose96.connections():
            if np.isnan(pose[[i, j]]).any():
                continue
            w = (gate96[i] + gate96[j]) / 2
            ax.plot(pose[[i, j], 0], pose[[i, j], 1], color="#bdb9ae", lw=0.8 + 2.2 * w,
                    alpha=0.35 + 0.55 * w, zorder=1, solid_capstyle="round")
        for k in np.argsort(gate96):  # strongest points on top
            if np.isnan(pose[k]).any():
                continue
            w = float(gate96[k])
            ax.scatter(pose[k, 0], pose[k, 1], s=8 + 150 * w ** 1.5, color=REGION_COLOURS[region_of[k]],
                       alpha=0.25 + 0.75 * w, edgecolors="white", linewidths=0.6, zorder=2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold")

        bx = fig.add_axes([0.66, 0.28, 0.31, 0.5])
        names = list(regions)
        vals = [regions[n] for n in names]
        bx.barh(range(len(names)), vals, color=[REGION_COLOURS[n] for n in names], height=0.6)
        for y, v in enumerate(vals):
            if v > 0.8:  # label inside the bar, so it stays within the axes
                bx.text(v - 0.02, y, f"{v:.2f}", va="center", ha="right", fontsize=10, color="white")
            else:
                bx.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=10)
        bx.set_yticks(range(len(names)))
        bx.set_yticklabels([n.replace(" (", "\n(") for n in names], fontsize=9.5)
        bx.invert_yaxis()
        bx.set_xlim(0, 1)
        bx.set_xlabel("mean gate weight", fontsize=10)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        bx.set_title("Gate by region", fontsize=11)
        fig.text(0.02, 0.015, "Larger, more opaque points: higher gate weight (0 = removed, 1 = passed "
                 "unchanged). Mean pose over the frames the model read.", fontsize=8.5, color="#5c636b")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
    finally:
        plt.close(fig)
    buf.seek(0)
    from PIL import Image
    return np.asarray(Image.open(buf).convert("RGB"))


# --- inference ------------------------------------------------------------------------------------------

def predict(video: str, corpus: str = DEFAULT_CORPUS, pose_mode: str = "performance") -> dict:
    """Video file -> top-5 signs, the 96-keypoint gate, its region means and the gate image."""
    import torch

    if corpus not in CORPORA:
        raise ValueError(f"unknown corpus {corpus!r}; choose one of {list(CORPORA)}")
    if pose_mode not in POSE_MODES:
        raise ValueError(f"unknown pose mode {pose_mode!r}; choose one of {POSE_MODES}")
    pipeline = CORPORA[corpus]["pipeline"]
    mode = "lightweight" if pipeline == "unisign" else pose_mode
    cap = MAX_FRAMES_PERFORMANCE if mode == "performance" else MAX_VIDEO_FRAMES
    model, vocab, row = load_model(corpus)

    t0 = time.perf_counter()
    points96, meta = pose96.estimate_video(video, pipeline, load_pose_model(mode), mode, max_frames=cap)
    t_pose = time.perf_counter() - t0
    x, kept = pose96.preprocess(points96)

    t1 = time.perf_counter()
    with torch.inference_mode():
        logits, gate = model.forward_with_gate(torch.from_numpy(x)[None])
    t_model = (time.perf_counter() - t1) * 1000
    prob = torch.softmax(logits[0], dim=-1).numpy()
    top = np.argsort(-prob)[:5]
    g96 = keypoint_gate(gate[0].numpy())
    return {
        "corpus": corpus, "checkpoint": row["path"], "pipeline": pipeline, "pose_mode": mode,
        "top5": [(vocab[i], float(prob[i])) for i in top],
        "gate96": g96, "gate_regions": region_means(g96),
        "frames_decoded": meta["n_frames"], "frames_read": int(len(kept)), "frame_cap": cap,
        "pose_seconds": t_pose, "model_ms": t_model,
        "image": draw_gate(mean_pose(points96, kept), g96, f"{corpus}: {vocab[top[0]]}"),
    }


def recognise(video, corpus: str, pose_mode: str):
    """Gradio callback: (top-5 label dict, gate image, note)."""
    import gradio as gr

    if not video:
        raise gr.Error("Upload a video (or record one with the webcam) first.")
    try:
        out = predict(video, corpus, pose_mode)
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    best, p = out["top5"][0]
    left = out["gate_regions"]["non-dominant (left) hand"]
    note = (f"**{best}** ({p:.0%}) &middot; {out['frames_decoded']} frames decoded, {out['frames_read']} read "
            f"by the model &middot; pose ({out['pipeline']}, {out['pose_mode']}) {out['pose_seconds']:.1f} s "
            f"&middot; PocketSign {out['model_ms']:.1f} ms on CPU<br>"
            f"Non-dominant (left) hand gate: **{left:.2f}** (low for one-handed signs, higher for two-handed "
            f"ones; Section 4.4 of the paper).<br>Model: `{out['checkpoint']}`")
    if out["frames_decoded"] >= out["frame_cap"]:
        note += f"<br>Only the first {out['frame_cap']} frames were read."
    return dict(out["top5"]), out["image"], note


# --- UI -------------------------------------------------------------------------------------------------

def example_videos():
    ex = HERE / "examples"
    rows = []
    for p in sorted(ex.glob("*.mp4")) if ex.is_dir() else []:
        # examples/<CORPUS>__<anything>.mp4 picks the corpus; anything else uses the default corpus.
        corpus = p.stem.split("__")[0] if "__" in p.stem else DEFAULT_CORPUS
        rows.append([str(p), corpus if corpus in CORPORA else DEFAULT_CORPUS, "performance"])
    return rows


DESCRIPTION = """
# PocketSign

**A lightweight and interpretable sign language recognizer for low-resource languages.**
0.61M parameters, trained from scratch on each corpus. Upload or record a short clip of **one sign**,
choose the corpus whose vocabulary it belongs to, and the demo returns the top-5 signs and the
**keypoint gate**: one weight per input keypoint, computed for this clip, that scales the input before
the encoder.

[Project page](https://cristianlazoquispe.github.io/PocketSign/) &middot;
[Code](https://github.com/CristianLazoQuispe/PocketSign) &middot;
[Models](https://huggingface.co/CristianLazoQuispe/PocketSign-models) &middot;
[LSP-132 dataset](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose)
"""

FOOTER = """
Each corpus uses the PocketSign model of the paper's Table 2. Pose: RTMPose whole-body through
[rtmlib](https://github.com/Tau-J/rtmlib) on CPU. LSP-132 uses Uni-Sign's extraction (lightweight mode,
hand points below 0.44 removed), as in the paper. WLASL100, MSASL100 and LSA64 were trained on
WholeBodyPose keypoints (performance mode, threshold 2.5); the default `performance` mode reproduces them,
while `lightweight` is about twice as fast but uses a recalibrated threshold, so its predictions can
differ slightly. Uploaded videos are processed in memory and not stored. This is a research demo, not an
interpreter: expect errors outside the recording conditions of each corpus (one signer, upper body and
both hands in view) and for signs outside the chosen vocabulary.
"""


def build_demo():
    import gradio as gr

    with gr.Blocks(title="PocketSign") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column(scale=5):
                video = gr.Video(label="Sign video", sources=["upload", "webcam"])
                corpus = gr.Dropdown(list(CORPORA), value=DEFAULT_CORPUS, label="Corpus (vocabulary)",
                                     info=" - ".join(f"{c}: {v['language']}" for c, v in CORPORA.items()))
                mode = gr.Dropdown(POSE_MODES, value="performance", label="Pose estimator mode",
                                   info="WLASL100 / MSASL100 / LSA64 only; LSP-132 always uses lightweight. "
                                        f"performance reads at most {MAX_FRAMES_PERFORMANCE} frames.")
                run = gr.Button("Recognise", variant="primary")
                ex = example_videos()
                if ex:
                    gr.Examples(ex, inputs=[video, corpus, mode], label="Examples")
            with gr.Column(scale=7):
                top5 = gr.Label(num_top_classes=5, label="Top-5 signs")
                note = gr.Markdown()
                gate = gr.Image(label="Keypoint gate on the skeleton", type="numpy", format="png",
                                interactive=False)
        gr.Markdown(FOOTER)
        run.click(recognise, inputs=[video, corpus, mode], outputs=[top5, gate, note],
                  concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build_demo().queue(max_size=8).launch()
