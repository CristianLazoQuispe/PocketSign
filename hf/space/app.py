"""PocketSign demo: a sign video -> WholeBodyPose (RTMW) whole-body keypoints -> 96 keypoints -> PocketSign ->
top-5 signs and the keypoint gate drawn on the skeleton, plus an animated skeleton of each sign to imitate.

Paper: "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages" (VISAPP 2027, under review). Code: https://github.com/CristianLazoQuispe/PocketSign
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pose96

HERE = Path(__file__).resolve().parent
MODELS_REPO = "CristianLazoQuispe/PocketSign-models"
DEMO_MODELS_REPO = "CristianLazoQuispe/PocketSign-demo-models"
HF = "https://huggingface.co"

# Table 2 PocketSign checkpoint of each corpus (path in MODELS_REPO); falls back to MANIFEST.csv's Table 2 row.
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
# Larger models of the earlier SignERT code (not in the paper), in DEMO_MODELS_REPO.
EXTENDED = {
    "ASLCitizen100-ext": {"corpus": "ASLCitizen100", "folder": "ASLCitizen100/signert_91b9db88",
                          "language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose"},
    "WLASL100-ext": {"corpus": "WLASL100", "folder": "WLASL100/signert_bc51fc8c",
                     "language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose"},
    "MSASL100-ext": {"corpus": "MSASL100", "folder": "MSASL100/signert_8bdb56bb",
                     "language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose"},
}
CORPUS_NAMES = {"ASLCitizen100": "ASL Citizen 100"}
MODEL_CHOICES = ([(f"{c} (paper)", c) for c in CORPORA]
                 + [(f"{CORPUS_NAMES.get(v['corpus'], v['corpus'])}: extended (earlier SignERT version)", k)
                    for k, v in EXTENDED.items()])
DEFAULT_MODEL = "WLASL100"
# Online dictionary search per language (None: no simple per-sign URL).
DICTIONARY = {"ASL": ("Signing Savvy", "https://www.signingsavvy.com/search/{}")}

# 'performance': training extractor of WLASL100 / MSASL100 / LSA64 / ASL Citizen; others faster, approximate.
POSE_MODES = list(pose96.POSE_MODES)
MAX_VIDEO_FRAMES = 240
MAX_FRAMES_PERFORMANCE = 150

# For local runs: local copies of the model repos (same layout) instead of the Hub.
LOCAL_DIRS = {MODELS_REPO: os.environ.get("PS_CKPT_DIR") or None,
              DEMO_MODELS_REPO: os.environ.get("PS_DEMO_CKPT_DIR") or None}
# Read access to the model repos while they are private (a Space secret); unset = anonymous access.
HF_TOKEN = os.environ.get("HF_TOKEN") or None

REGION_COLOURS = {"body": "#8a8a85", "non-dominant (left) hand": "#d0592a",
                  "dominant (right) hand": "#2f6fb0", "face": "#1f9d6e"}


# --- checkpoints ----------------------------------------------------------------------------------------

def _download(filename: str, repo: str = MODELS_REPO) -> str:
    local_dir = LOCAL_DIRS.get(repo)
    if local_dir:
        p = Path(local_dir) / filename
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found (local copy of {repo})")
        return str(p)
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, filename, token=HF_TOKEN)
    except Exception as e:
        hint = "" if HF_TOKEN else " (if the repository is private, set an HF_TOKEN secret with read access)"
        raise RuntimeError(f"could not download {repo}/{filename}{hint}: {e}") from e


@lru_cache(maxsize=2)
def manifest_rows(repo: str = MODELS_REPO) -> list[dict]:
    with open(_download("MANIFEST.csv", repo), newline="", encoding="utf-8") as f:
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


def model_files(key: str) -> tuple[str, str, str]:
    """(repo, model.pth path, sha256 from the repo's MANIFEST.csv) of a model choice."""
    if key in CORPORA:
        row = checkpoint_row(key)
        return MODELS_REPO, row["path"], row.get("sha256", "")
    path = f"{EXTENDED[key]['folder']}/model.pth"
    sha = {r["path"]: r.get("sha256", "") for r in manifest_rows(DEMO_MODELS_REPO)}.get(path, "")
    return DEMO_MODELS_REPO, path, sha


def model_info(key: str) -> dict:
    """Corpus, language and extraction pipeline of a model choice."""
    if key in CORPORA:
        return {"corpus": key, **CORPORA[key]}
    return EXTENDED[key]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vocab(corpus: str) -> list[str]:
    return json.loads((HERE / "labels" / f"{corpus}.json").read_text(encoding="utf-8"))["glosses"]


@lru_cache(maxsize=len(CORPORA) + len(EXTENDED))
def load_model(key: str):
    """(model, glosses in column order, repo, model.pth path) of a model choice."""
    import torch
    from pocketsign_model import build_pocketsign, load_state_dict

    repo, path, sha = model_files(key)
    local = _download(path, repo)
    if sha and _sha256(local) != sha:
        raise RuntimeError(f"{path}: sha256 does not match {repo}/MANIFEST.csv")
    cfg = json.loads(Path(_download(path.rsplit("/", 1)[0] + "/config.json", repo)).read_text(encoding="utf-8"))
    id2label = cfg.get("id2label") or {}
    labels = [id2label[str(i)] for i in range(len(id2label))]
    if key in CORPORA:  # the run's class order must match labels/
        vocab = load_vocab(key)
        if labels and labels != vocab:
            raise ValueError(f"labels/{key}.json differs from the id2label of {path}")
    else:
        vocab = labels
    state = load_state_dict(local)
    n_cls = state["linear_class.weight"].shape[0]
    if n_cls != len(vocab):
        raise ValueError(f"{path}: {n_cls} classes, but {len(vocab)} glosses")
    b = cfg.get("build_model") or {}
    arch = {"hidden_dim": b.get("hidden_dim", 192), "num_heads": b.get("num_heads", 4),
            "num_layers": b.get("num_layers_1", 3), "dim_feedforward": b.get("dim_feedforward_encoder", 64)}
    model = build_pocketsign(n_cls, **arch)
    model.load_state_dict(state, strict=True)
    model.eval()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    print(f"[PocketSign] {key}: {repo}/{path} ({n_cls} classes)", flush=True)
    return model, vocab, repo, path


def class_list_url(key: str) -> str:
    """The file listing the classes of a model choice on the Hub."""
    if key in CORPORA:
        return f"{HF}/{MODELS_REPO}/blob/main/{CHECKPOINTS[key].rsplit('/', 1)[0]}/config.json"
    return f"{HF}/{DEMO_MODELS_REPO}/blob/main/{EXTENDED[key]['folder']}/labels.json"


@lru_cache(maxsize=len(POSE_MODES))
def load_pose_model(mode: str):
    return pose96.build_pose_model(mode)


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


def draw_gate(pose: np.ndarray, gate96: np.ndarray, title: str, aspect: float = 1.0) -> np.ndarray:
    """The gate on the mean skeleton plus the per-region means, as an RGB image `[H, W, 3]` uint8.

    `pose` is in frame units (x / width, y / height); `aspect` = width / height restores the true shape.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    region_of = np.empty(96, dtype=object)
    for r, idx in pose96.REGIONS.items():
        region_of[idx] = r
    regions = region_means(gate96)
    pose = np.array(pose, dtype=np.float64)
    pose[:, 0] *= aspect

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


# --- signs to imitate -----------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def load_skeletons(corpus: str) -> dict:
    """One training clip per class of `corpus`: glosses, offsets, points `[N, 96, 2]` (frame units), aspect."""
    with np.load(_download(f"skeletons/{corpus}.npz", DEMO_MODELS_REPO)) as z:
        return {k: z[k] for k in z.files}


def _hex_bgr(colour: str) -> tuple[int, int, int]:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


@lru_cache(maxsize=64)
def skeleton_gif(corpus: str, gloss: str, height: int = 360) -> str:
    """Animated 96-point skeleton of the training clip of `gloss`, as a GIF file path."""
    import cv2
    from PIL import Image

    sk = load_skeletons(corpus)
    glosses = [str(g) for g in sk["glosses"]]
    if gloss not in glosses:
        raise ValueError(f"no skeleton for {gloss!r} in {corpus}")
    i = glosses.index(gloss)
    seq = sk["points"][sk["offsets"][i]:sk["offsets"][i + 1]].astype(np.float64)
    seq[..., 0] *= float(sk["aspect"][i])  # frame units -> square units
    valid = ~np.all(seq == 0, axis=-1)
    pts = seq[valid]
    lo, hi = pts.min(0), pts.max(0)
    span = (hi - lo).max() * 1.15
    centre = (lo + hi) / 2
    scale = height / span
    width = int(round(height * min(1.6, max(0.8, (hi - lo)[0] / max((hi - lo)[1], 1e-6)))))
    offset = np.array([width, height]) / 2 - centre * scale
    region_of = np.empty(96, dtype=object)
    for r, idx in pose96.REGIONS.items():
        region_of[idx] = r
    frames = []
    for t in range(len(seq)):
        img = np.full((height, width, 3), 255, np.uint8)
        xy = (seq[t] * scale + offset).round().astype(int)
        for a, b in pose96.connections():
            if valid[t, a] and valid[t, b]:
                cv2.line(img, tuple(xy[a]), tuple(xy[b]), _hex_bgr(REGION_COLOURS[region_of[b]]), 2, cv2.LINE_AA)
        for k in np.flatnonzero(valid[t]):
            cv2.circle(img, tuple(xy[k]), 2, _hex_bgr(REGION_COLOURS[region_of[k]]), -1, cv2.LINE_AA)
        frames.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    out = Path(tempfile.gettempdir()) / "pocketsign_skeletons" / f"{corpus}__{re.sub(r'[^A-Za-z0-9]+', '_', gloss)}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    return str(out)


def dictionary_link(language: str, gloss: str) -> str:
    """Markdown link to an online dictionary search for `gloss`, or '' when the language has none."""
    key = language.split("(")[-1].split(")")[0]
    if key not in DICTIONARY:
        return ""
    name, url = DICTIONARY[key]
    word = re.sub(r"\d+$", "", gloss).strip().lower()
    return f"[{name}: {word}]({url.format(word.replace(' ', '%20'))})"


# --- inference ------------------------------------------------------------------------------------------

def predict(video: str, model_key: str = DEFAULT_MODEL, pose_mode: str = "performance") -> dict:
    """Video file -> top-5 signs, the 96-keypoint gate, its region means and the gate image."""
    import torch

    if model_key not in CORPORA and model_key not in EXTENDED:
        raise ValueError(f"unknown model {model_key!r}; choose one of {[k for _, k in MODEL_CHOICES]}")
    if pose_mode not in POSE_MODES:
        raise ValueError(f"unknown pose mode {pose_mode!r}; choose one of {POSE_MODES}")
    info = model_info(model_key)
    pipeline = info["pipeline"]
    mode = "lightweight" if pipeline == "unisign" else pose_mode
    cap = MAX_FRAMES_PERFORMANCE if mode == "performance" else MAX_VIDEO_FRAMES
    model, vocab, repo, path = load_model(model_key)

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
        "model": model_key, "corpus": info["corpus"], "checkpoint": f"{repo}/{path}", "pipeline": pipeline,
        "pose_mode": mode, "top5": [(vocab[i], float(prob[i])) for i in top],
        "gate96": g96, "gate_regions": region_means(g96),
        "frames_decoded": meta["n_frames"], "frames_read": int(len(kept)), "frame_cap": cap,
        "pose_seconds": t_pose, "model_ms": t_model,
        "image": draw_gate(mean_pose(points96, kept), g96, f"{info['corpus']}: {vocab[top[0]]}",
                           meta["width"] / max(meta["height"], 1)),
    }


def recognise(video, model_key: str, pose_mode: str):
    """Gradio callback: (top-5 label dict, gate image, note)."""
    import gradio as gr

    if not video:
        raise gr.Error("Upload a video (or record one with the webcam) first.")
    try:
        out = predict(video, model_key, pose_mode)
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    best, p = out["top5"][0]
    left = out["gate_regions"]["non-dominant (left) hand"]
    note = (f"**{best}** ({p:.0%}) &middot; {out['frames_decoded']} frames decoded, {out['frames_read']} read "
            f"by the model &middot; pose ({out['pipeline']}, {out['pose_mode']}) {out['pose_seconds']:.1f} s "
            f"&middot; model {out['model_ms']:.1f} ms on CPU<br>"
            f"Non-dominant (left) hand gate: **{left:.2f}** (low for one-handed signs, higher for two-handed "
            f"ones; Section 4.4 of the paper).<br>Model: `{out['checkpoint']}`")
    if out["frames_decoded"] >= out["frame_cap"]:
        note += f"<br>Only the first {out['frame_cap']} frames were read."
    return dict(out["top5"]), out["image"], note


def model_glosses(key: str) -> list[str]:
    """Glosses of a model choice in display order (no download for the paper models)."""
    if key in CORPORA:
        return sorted(load_vocab(key))
    path = _download(f"{EXTENDED[key]['folder']}/labels.json", DEMO_MODELS_REPO)
    return sorted(json.loads(Path(path).read_text(encoding="utf-8"))["glosses"])


def model_note(key: str) -> str:
    info = model_info(key)
    kind = "paper model (Table 2)" if key in CORPORA else "extended model (earlier SignERT version, not in the paper)"
    return f"{info['language']} &middot; {kind} &middot; [class list]({class_list_url(key)})"


def imitate(model_key: str, gloss: str):
    """Gradio callback: (skeleton GIF path, dictionary link)."""
    import gradio as gr

    if not gloss:
        raise gr.Error("Choose a sign first.")
    info = model_info(model_key)
    try:
        gif = skeleton_gif(info["corpus"], gloss)
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    link = dictionary_link(info["language"], gloss)
    note = (f"**{gloss}**: our keypoints of one training clip of {CORPUS_NAMES.get(info['corpus'], info['corpus'])}."
            + (f" Reference: {link}." if link else ""))
    return gif, note


# --- UI -------------------------------------------------------------------------------------------------

def example_videos():
    ex = HERE / "examples"
    rows = []
    for p in sorted(ex.glob("*.mp4")) if ex.is_dir() else []:
        # examples/<MODEL>__<anything>.mp4 picks the model; anything else uses the default model.
        key = p.stem.split("__")[0] if "__" in p.stem else DEFAULT_MODEL
        rows.append([str(p), key if key in CORPORA or key in EXTENDED else DEFAULT_MODEL, "performance"])
    return rows


DESCRIPTION = """
# PocketSign

**A lightweight and interpretable sign language recognizer for low-resource languages.**
0.61M parameters, trained from scratch on each corpus. Upload or record a short clip of **one sign**,
choose the model whose vocabulary it belongs to, and the demo returns the top-5 signs and the
**keypoint gate**: one weight per input keypoint, computed for this clip, that scales the input before
the encoder. Not sure how a sign looks? Pick it under *Signs to imitate*.

[Project page](https://cristianlazoquispe.github.io/PocketSign/) &middot;
[Code](https://github.com/CristianLazoQuispe/PocketSign) &middot;
[Models](https://huggingface.co/CristianLazoQuispe/PocketSign-models) &middot;
[LSP-132 dataset](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose)
"""

FOOTER = """
Models: the PocketSign model of the paper's Table 2 for each corpus, plus three *extended* models trained with
the earlier SignERT code (ASL Citizen 100, WLASL100, MSASL100; up to 3.4M parameters; not in the paper;
[PocketSign-demo-models](https://huggingface.co/CristianLazoQuispe/PocketSign-demo-models)).
Pose: YOLOX + RTMW whole-body through [WholeBodyPose](https://github.com/CristianLazoQuispe/WholebodyPoseEstimation)
(ONNX Runtime, CPU). Pose modes: `performance` (default) is the extractor the WLASL100, MSASL100, LSA64 and
ASL Citizen models were trained on; `balanced` / `lightweight` are faster and approximate. LSP-132 always uses
its training extractor (Uni-Sign's pipeline, lightweight mode). Signs to imitate are skeletons drawn from our
keypoints of one training clip; dictionary links go to an external site. Uploaded videos are processed in memory
and not stored. Research demo, not an interpreter: expect errors outside each corpus's recording conditions
(one signer, upper body and both hands in view) and for signs outside its vocabulary.

Licence: demo code Apache-2.0; PocketSign weights and skeletons CC BY-NC-SA 4.0 (non-commercial; source
dataset terms also apply); RTMW / YOLOX weights upstream Apache-2.0, trained on non-commercial data.
"""


def build_demo():
    import gradio as gr

    with gr.Blocks(title="PocketSign") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column(scale=5):
                video = gr.Video(label="Sign video", sources=["upload", "webcam"])
                model = gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="Model (vocabulary)")
                info = gr.Markdown(model_note(DEFAULT_MODEL))
                mode = gr.Dropdown(POSE_MODES, value="performance", label="Pose estimator mode",
                                   info="LSP-132 always uses lightweight. "
                                        f"performance reads at most {MAX_FRAMES_PERFORMANCE} frames.")
                run = gr.Button("Recognise", variant="primary")
                ex = example_videos()
                if ex:
                    gr.Examples(ex, inputs=[video, model, mode], label="Examples")
            with gr.Column(scale=7):
                top5 = gr.Label(num_top_classes=5, label="Top-5 signs")
                note = gr.Markdown()
                gate = gr.Image(label="Keypoint gate on the skeleton", type="numpy", format="png",
                                interactive=False)
        with gr.Accordion("Signs to imitate", open=False):
            with gr.Row():
                with gr.Column(scale=5):
                    gloss = gr.Dropdown(model_glosses(DEFAULT_MODEL), value=None, label="Sign")
                    show = gr.Button("Show skeleton")
                    sign_note = gr.Markdown()
                with gr.Column(scale=7):
                    skeleton = gr.Image(label="Skeleton (one training clip)", type="filepath",
                                        interactive=False, height=380)
        gr.Markdown(FOOTER)

        def on_model(key):
            return model_note(key), gr.update(choices=model_glosses(key), value=None)

        model.change(on_model, inputs=model, outputs=[info, gloss])
        run.click(recognise, inputs=[video, model, mode], outputs=[top5, gate, note], concurrency_limit=1)
        show.click(imitate, inputs=[model, gloss], outputs=[skeleton, sign_note])
    return demo


if __name__ == "__main__":
    pose96.download_pose_weights()
    build_demo().queue(max_size=8).launch()
