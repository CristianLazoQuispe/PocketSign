"""PocketSign demo: a sign video -> RTMPose whole-body keypoints -> 96 keypoints -> PocketSign ->
top-5 signs and the keypoint gate drawn on the skeleton.

Paper: "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages" (VISAPP 2027, under review). Code: https://github.com/CristianLazoQuispe/PocketSign
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pose96

HERE = Path(__file__).resolve().parent
MODELS_REPO = "CristianLazoQuispe/PocketSign-models"

# The PocketSign checkpoint each corpus uses, as a path inside MODELS_REPO
# (<corpus>/pocketsign/<run>/model.pth). None = read it from the repo's MANIFEST.csv: the row with this
# corpus, model 'pocketsign', the main results table (Table 2) and a model.pth path. Write the exact
# path here to pin a checkpoint (or to fix a wrong pick); the startup log prints what was resolved.
CHECKPOINTS: dict[str, str | None] = {
    "WLASL100": None,
    "LSA64": None,
    "LSP-132": None,
}
MAIN_TABLE = "2"

CORPORA = {
    "WLASL100": {"language": "American Sign Language (ASL)", "pipeline": "wholebodypose"},
    "LSA64": {"language": "Argentinian Sign Language (LSA)", "pipeline": "wholebodypose"},
    "LSP-132": {"language": "Peruvian Sign Language (LSP)", "pipeline": "unisign"},
}
# The free CPU tier cannot run 'performance' on long clips; lightweight is also exactly what LSP-132
# was extracted with.
POSE_MODES = ["lightweight", "balanced", "performance"]
MAX_VIDEO_FRAMES = 240
MAX_FRAMES_PERFORMANCE = 120

# For local runs: a local copy of the models repo (same layout) instead of the Hub.
LOCAL_CKPT_DIR = os.environ.get("PS_CKPT_DIR")
HF_TOKEN = os.environ.get("HF_TOKEN")  # the models repo is private until the review decision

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
    return hf_hub_download(MODELS_REPO, filename, token=HF_TOKEN)


@lru_cache(maxsize=1)
def manifest_rows() -> list[dict]:
    with open(_download("MANIFEST.csv"), newline="") as f:
        return list(csv.DictReader(f))


def checkpoint_path(corpus: str) -> str:
    """The model.pth of `corpus` inside MODELS_REPO: CHECKPOINTS[corpus], else from MANIFEST.csv."""
    if CHECKPOINTS.get(corpus):
        return CHECKPOINTS[corpus]
    rows = [r for r in manifest_rows()
            if r.get("corpus") == corpus and r.get("model", "").lower() == "pocketsign"
            and r.get("path", "").endswith("model.pth")]
    main = [r for r in rows if MAIN_TABLE in re.findall(r"\d+", str(r.get("paper_table", "")))]
    rows = main or rows
    if not rows:
        raise LookupError(f"no PocketSign model.pth for {corpus} in {MODELS_REPO}/MANIFEST.csv; "
                          f"set CHECKPOINTS[{corpus!r}] in app.py")
    # Several runs: the one with the highest reported top-1 (the 'best run' of Table 2).
    def top1(r):
        try:
            return float(r.get("metric_top1") or "nan")
        except ValueError:
            return float("nan")
    rows.sort(key=lambda r: (np.nan_to_num(top1(r), nan=-1.0), r["path"]), reverse=True)
    return rows[0]["path"]


@lru_cache(maxsize=len(CORPORA))
def load_model(corpus: str):
    import torch
    from pocketsign_model import build_pocketsign, load_state_dict

    vocab = json.loads((HERE / "labels" / f"{corpus}.json").read_text(encoding="utf-8"))["glosses"]
    path = checkpoint_path(corpus)
    state = load_state_dict(_download(path))
    n_cls = state["linear_class.weight"].shape[0]
    if n_cls != len(vocab):
        raise ValueError(f"{path}: {n_cls} classes, but labels/{corpus}.json has {len(vocab)} glosses")
    model = build_pocketsign(n_cls)
    model.load_state_dict(state, strict=True)
    model.eval()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    print(f"[PocketSign] {corpus}: {MODELS_REPO}/{path} ({n_cls} classes)", flush=True)
    return model, vocab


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


def draw_gate(pose: np.ndarray, gate96: np.ndarray, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    region_of = np.empty(96, dtype=object)
    for r, idx in pose96.REGIONS.items():
        region_of[idx] = r
    regions = region_means(gate96)

    fig = plt.figure(figsize=(8.6, 5.6), dpi=110)
    ax = fig.add_axes([0.02, 0.06, 0.56, 0.84])
    for i, j in pose96.connections():
        if np.isnan(pose[[i, j]]).any():
            continue
        w = (gate96[i] + gate96[j]) / 2
        ax.plot(pose[[i, j], 0], pose[[i, j], 1], color="#bdb9ae", lw=0.8 + 2.2 * w, alpha=0.35 + 0.55 * w,
                zorder=1, solid_capstyle="round")
    order = np.argsort(gate96)  # strongest points on top
    for k in order:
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
        bx.text(min(v + 0.02, 0.86), y, f"{v:.2f}", va="center", fontsize=10)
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
    return fig


# --- inference ------------------------------------------------------------------------------------------

def recognise(video, corpus: str, pose_mode: str):
    import gradio as gr
    import torch

    if not video:
        raise gr.Error("Upload a video (or pick an example) first.")
    if corpus not in CORPORA:
        raise gr.Error(f"Unknown corpus {corpus!r}.")
    pipeline = CORPORA[corpus]["pipeline"]
    mode = "lightweight" if pipeline == "unisign" else pose_mode
    cap = MAX_FRAMES_PERFORMANCE if mode == "performance" else MAX_VIDEO_FRAMES

    try:
        model, vocab = load_model(corpus)
    except Exception as e:
        raise gr.Error(f"Could not load the {corpus} model: {e}") from e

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
    label = {vocab[i]: float(prob[i]) for i in top}

    g96 = keypoint_gate(gate[0].numpy())
    regions = region_means(g96)
    fig = draw_gate(mean_pose(points96, kept), g96, f"{corpus}: {vocab[top[0]]}")

    note = (f"**{vocab[top[0]]}** ({prob[top[0]]:.0%}) &middot; {meta['n_frames']} frames decoded, "
            f"{len(kept)} read by the model &middot; pose ({pipeline}, {mode}) {t_pose:.1f} s &middot; "
            f"PocketSign {t_model:.1f} ms on CPU<br>"
            f"Non-dominant (left) hand gate: **{regions['non-dominant (left) hand']:.2f}** "
            "(low for one-handed signs, higher for two-handed ones; Section 4.4 of the paper).")
    if meta["n_frames"] >= cap:
        note += f"<br>Only the first {cap} frames were read."
    return label, fig, note


# --- UI -------------------------------------------------------------------------------------------------

def example_videos():
    ex = HERE / "examples"
    rows = []
    for p in sorted(ex.glob("*.mp4")) if ex.is_dir() else []:
        # examples/<CORPUS>__<anything>.mp4 picks the corpus; anything else defaults to LSP-132.
        corpus = p.stem.split("__")[0] if "__" in p.stem else "LSP-132"
        rows.append([str(p), corpus if corpus in CORPORA else "LSP-132", "lightweight"])
    return rows


DESCRIPTION = """
# PocketSign

**A lightweight and interpretable sign language recognizer for low-resource languages.**
0.61M parameters, trained from scratch on each corpus. Upload a short clip of **one sign**, choose the
corpus whose vocabulary it belongs to, and the demo returns the top-5 signs and the **keypoint gate**:
one weight per input keypoint, computed for this clip, that scales the input before the encoder.

[Project page](https://cristianlazoquispe.github.io/PocketSign/) &middot;
[Code](https://github.com/CristianLazoQuispe/PocketSign) &middot;
[Models](https://huggingface.co/CristianLazoQuispe/PocketSign-models) &middot;
[LSP-132 dataset](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose)
"""

FOOTER = """
Pose: RTMPose whole-body through [rtmlib](https://github.com/Tau-J/rtmlib) on CPU. LSP-132 uses
Uni-Sign's extraction (lightweight mode, hand points below 0.44 removed), as in the paper. WLASL100 and
LSA64 were trained on WholeBodyPose keypoints (performance mode, threshold 2.5); on this CPU the demo
defaults to lightweight mode with a recalibrated threshold, so predictions can differ from the paper's.
Uploaded videos are processed in memory and not stored. This is a research demo, not an interpreter:
expect errors outside the recording conditions of each corpus (one signer, upper body and both hands
in view).
"""


def build_demo():
    import gradio as gr

    with gr.Blocks(title="PocketSign") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column(scale=5):
                video = gr.Video(label="Sign video", sources=["upload", "webcam"])
                corpus = gr.Radio(list(CORPORA), value="LSP-132", label="Corpus (vocabulary)",
                                  info="WLASL100: 100 ASL signs - LSA64: 64 Argentinian signs - "
                                       "LSP-132: 132 Peruvian signs")
                mode = gr.Dropdown(POSE_MODES, value="lightweight", label="Pose estimator mode",
                                   info="WLASL100 / LSA64 only; LSP-132 always uses lightweight")
                run = gr.Button("Recognise", variant="primary")
                ex = example_videos()
                if ex:
                    gr.Examples(ex, inputs=[video, corpus, mode], label="Examples")
            with gr.Column(scale=7):
                top5 = gr.Label(num_top_classes=5, label="Top-5 signs")
                note = gr.Markdown()
                plot = gr.Plot(label="Keypoint gate on the skeleton")
        gr.Markdown(FOOTER)
        run.click(recognise, inputs=[video, corpus, mode], outputs=[top5, plot, note])
    return demo


if __name__ == "__main__":
    build_demo().queue(max_size=8).launch()
