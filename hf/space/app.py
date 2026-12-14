"""PocketSign demo: a sign video -> WholeBodyPose (RTMW) whole-body keypoints -> 96 keypoints -> PocketSign ->
top-5 signs and the keypoint gate drawn on the skeleton, plus an animated skeleton of each sign to imitate.

Paper: "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages" (VISAPP 2027, accepted). Code: https://github.com/CristianLazoQuispe/PocketSign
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
from wholebodypose.video.converters import ensure_constant_fps

HERE = Path(__file__).resolve().parent
MODELS_REPO = "CristianLazoQuispe/PocketSign-models"
DEMO_MODELS_REPO = "CristianLazoQuispe/PocketSign-demo-models"  # PocketSign-L and the skeletons to imitate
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
    # Demo only, not in the paper (DEMO_MODELS_REPO): PocketSign on ASL Citizen 100, and PocketSign-L, the same
    # model with 6 encoder layers and a 1024-wide feed-forward (3.4M parameters).
    "ASLCitizen100": {"language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose",
                      "folder": "ASLCitizen100/pocketsign"},
    "ASLCitizen100-L": {"language": "American Sign Language (ASL), 100 signs", "pipeline": "wholebodypose",
                        "corpus": "ASLCitizen100", "folder": "ASLCitizen100/pocketsign_l"},
}
MODEL_CHOICES = [(f"PocketSign · {c}", c) for c in CORPORA if "folder" not in CORPORA[c]] + [
    ("PocketSign · ASL Citizen 100 (not in the paper)", "ASLCitizen100"),
    ("PocketSign-L · ASL Citizen 100 (not in the paper)", "ASLCitizen100-L")]
DEFAULT_MODEL = "WLASL100"
# Online dictionary search per language (None: no simple per-sign URL).
DICTIONARY = {"ASL": ("Signing Savvy", "https://www.signingsavvy.com/search/{}")}

# 'performance': training extractor of WLASL100 / MSASL100 / LSA64; 'lightweight' (default) is the fastest.
POSE_MODES = list(pose96.POSE_MODES)
MAX_VIDEO_FRAMES = 240
MAX_FRAMES_PERFORMANCE = 150
# Default pose estimator, as in the WholeBodyPose Space: RTMPose-lite (YOLOX-tiny + RTMW-m 256), ~10 fps.
DEFAULT_POSE_MODE = "lightweight"
# WholeBodyPose pipelines read every round(fps / POSE_FPS)-th frame.
POSE_FPS = 10

# For local runs: local copies of the model repos (same layout) instead of the Hub.
LOCAL_DIRS = {MODELS_REPO: os.environ.get("PS_CKPT_DIR") or None,
              DEMO_MODELS_REPO: os.environ.get("PS_DEMO_CKPT_DIR") or None}
# Read access to the model repos while they are private (a Space secret); unset = anonymous access.
HF_TOKEN = os.environ.get("HF_TOKEN") or None

REGION_COLOURS = {"body": "#94a3b8", "non-dominant (left) hand": "#a855f7",
                  "dominant (right) hand": "#2563eb", "face": "#14b8a6"}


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
    folder = CORPORA[key].get("folder")
    if folder:
        path = f"{folder}/model.pth"
        return DEMO_MODELS_REPO, path, {r["path"]: r.get("sha256", "") for r in manifest_rows(DEMO_MODELS_REPO)}[path]
    row = checkpoint_row(key)
    return MODELS_REPO, row["path"], row.get("sha256", "")


def model_info(key: str) -> dict:
    """Corpus, language and extraction pipeline of a model choice."""
    return {"corpus": key, **CORPORA[key]}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vocab(corpus: str) -> list[str]:
    return json.loads((HERE / "labels" / f"{corpus}.json").read_text(encoding="utf-8"))["glosses"]


@lru_cache(maxsize=len(CORPORA))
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
    corpus = model_info(key)["corpus"]
    vocab = load_vocab(corpus)  # the run's class order must match labels/
    if labels and labels != vocab:
        raise ValueError(f"labels/{corpus}.json differs from the id2label of {path}")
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
    folder = CORPORA[key].get("folder")
    if folder:
        return f"{HF}/{DEMO_MODELS_REPO}/blob/main/{folder}/labels.json"
    return f"{HF}/{MODELS_REPO}/blob/main/{CHECKPOINTS[key].rsplit('/', 1)[0]}/config.json"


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


def draw_gate(pose: np.ndarray, gate96: np.ndarray, aspect: float = 1.0) -> np.ndarray:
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

    fig = plt.figure(figsize=(6.4, 4.2), dpi=160)
    try:
        ax = fig.add_axes([0.02, 0.03, 0.56, 0.86])
        for i, j in pose96.connections():
            if np.isnan(pose[[i, j]]).any():
                continue
            w = (gate96[i] + gate96[j]) / 2
            ax.plot(pose[[i, j], 0], pose[[i, j], 1], color="#cbd5e1", lw=0.8 + 2.2 * w,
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

        bx = fig.add_axes([0.68, 0.22, 0.29, 0.56])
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
        for s in ("left", "bottom"):
            bx.spines[s].set_color("#cbd5e1")
        bx.tick_params(colors="#334155", labelsize=9)
        bx.set_title("Gate by region", fontsize=11)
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

def video_fps(path: str) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return fps if fps > 0 else POSE_FPS


def predict(video: str, model_key: str = DEFAULT_MODEL, pose_mode: str = DEFAULT_POSE_MODE) -> dict:
    """Video file -> top-5 signs, the 96-keypoint gate, its region means and the gate image."""
    import torch

    if model_key not in CORPORA:
        raise ValueError(f"unknown model {model_key!r}; choose one of {[k for _, k in MODEL_CHOICES]}")
    if pose_mode not in POSE_MODES:
        raise ValueError(f"unknown pose mode {pose_mode!r}; choose one of {POSE_MODES}")
    info = model_info(model_key)
    pipeline = info["pipeline"]
    mode = "lightweight" if pipeline == "unisign" else pose_mode
    cap = MAX_FRAMES_PERFORMANCE if mode == "performance" else MAX_VIDEO_FRAMES
    model, vocab, repo, path = load_model(model_key)

    t0 = time.perf_counter()
    video, _ = ensure_constant_fps(video, tempfile.mkdtemp(prefix="ps_cfr_"))  # webcam WebM is variable-rate
    step = max(1, round(video_fps(video) / POSE_FPS)) if pipeline == "wholebodypose" else 1
    points96, meta = pose96.estimate_video(video, pipeline, load_pose_model(mode), mode, max_frames=cap, step=step)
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
        "frames_decoded": meta["n_frames"], "video_fps": meta["fps"], "frame_step": step,
        "frames_read": int(len(kept)), "frame_cap": cap,
        "pose_seconds": t_pose, "model_ms": t_model,
        "image": draw_gate(mean_pose(points96, kept), g96, meta["width"] / max(meta["height"], 1)),
    }


def recognise(video, model_key: str, pose_mode: str):
    """Gradio callback: (top-5 label dict, gate image, summary, details)."""
    import gradio as gr

    if not video:
        raise gr.Error("Upload a video (or record one with the webcam) first.")
    try:
        out = predict(video, model_key, pose_mode)
    except Exception as e:
        raise gr.Error(f"{type(e).__name__}: {e}") from e
    best, p = out["top5"][0]
    left = out["gate_regions"]["non-dominant (left) hand"]
    summary = (f"**{best}** {p:.0%} &middot; {out['frames_read']} frames &middot; model {out['model_ms']:.1f} ms (CPU)"
               f" &middot; non-dominant hand gate **{left:.2f}**")
    details = (f"- Frames: {out['frames_decoded']} at {out['video_fps'] / out['frame_step']:.0f} fps"
               f", 1 of every {out['frame_step']}, {out['frames_read']} read by the model"
               + (f" (only the first {out['frame_cap']} are read)" if out["frames_decoded"] >= out["frame_cap"] else "")
               + f"\n- Pose: {out['pipeline']}, {out['pose_mode']} mode, {out['pose_seconds']:.1f} s"
               f"\n- Non-dominant hand gate: low for one-handed signs, higher for two-handed ones (paper, Section 4.4)"
               f"\n- Gate figure: larger, more opaque points have a higher weight (0 = removed, 1 = passed unchanged);"
               f" mean pose over the frames the model read"
               f"\n- Checkpoint: `{out['checkpoint']}`")
    return dict(out["top5"]), out["image"], summary, details


def model_glosses(key: str) -> list[str]:
    """Glosses of a model choice in display order."""
    return sorted(load_vocab(model_info(key)["corpus"]))


def model_note(key: str) -> str:
    info = model_info(key)
    if "folder" not in info:
        kind = "PocketSign, paper Table 2"
    elif key.endswith("-L"):
        kind = ("PocketSign-L: the same model with more layers (6 instead of 3, 3.4M parameters), more accurate; "
                "not in the paper")
    else:
        kind = "PocketSign (0.61M parameters), not in the paper"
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
    note = (f"**{gloss}**: our keypoints of one training clip of {info['corpus']}."
            + (f" Reference: {link}." if link else ""))
    return gif, note


# --- UI -------------------------------------------------------------------------------------------------

# Spanish gloss of the LSA64 examples, shown next to the English vocabulary entry.
EXAMPLE_GLOSS_ES = {"Thanks": "Gracias", "Water": "Agua", "Birthday": "Cumpleaños"}


def example_videos():
    ex = HERE / "examples"
    rows, labels = [], []
    for p in sorted(ex.glob("*.mp4")) if ex.is_dir() else []:
        # examples/<MODEL>__<gloss>.mp4 picks the model; anything else uses the default model.
        key = p.stem.split("__")[0] if "__" in p.stem else DEFAULT_MODEL
        key = key if key in CORPORA else DEFAULT_MODEL
        gloss = p.stem.split("__", 1)[-1].replace("_", " ")
        es = EXAMPLE_GLOSS_ES.get(gloss)
        labels.append(f"{gloss.upper()}{' / ' + es.upper() if es else ''} ({key})")
        rows.append([str(p), key, DEFAULT_POSE_MODE])
    return rows, labels


PAGE_URL = "https://cristianlazoquispe.github.io/PocketSign/"
REPO_URL = "https://github.com/CristianLazoQuispe/PocketSign"
WBP_URL = "https://github.com/CristianLazoQuispe/WholebodyPoseEstimation"

CSS = """
.gradio-container { width: 100% !important; max-width: 1280px !important; margin: auto !important; }
#ps-header { text-align: center; padding: 8px 0 4px; }
#ps-header h1 { font-size: 1.9rem; margin: 0 0 6px; color: #0c4a6e; }
#ps-header p { margin: 0 auto 10px; max-width: 820px; color: var(--body-text-color); opacity: .8; }
#ps-links { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }
#ps-links a, #ps-links span { padding: 5px 14px; border-radius: 999px; border: 1px solid #7dd3fc;
                              background: #e0f2fe; color: #0369a1; text-decoration: none; font-size: 0.875rem;
                              font-weight: 600; }
#ps-links a:hover { background: #bae6fd; border-color: #38bdf8; color: #075985; }
#ps-links span { background: transparent; border-color: #bae6fd; color: #64748b; cursor: default; }
#ps-links small { font-weight: 500; margin-left: 4px; }
.summary { min-height: 1.5em; }
.about { max-width: 980px; margin: 0 auto; min-width: 0; }
.about table { font-size: 0.875rem; display: block; overflow-x: auto; border: none !important;
               max-width: calc(100vw - 80px); }
.about td, .about th { padding: 4px 8px !important; }
"""

HEADER_HTML = f"""
<div id="ps-header">
  <h1>PocketSign</h1>
  <p>Lightweight, interpretable sign language recognition: a 0.61M-parameter pose transformer trained from
  scratch on each language. Upload or record one sign and get the top-5 signs and the keypoint gate.</p>
  <div id="ps-links">
    <span title="VISAPP 2027, accepted; PDF coming soon">Paper<small>soon</small></span>
    <a href="{PAGE_URL}" target="_blank" rel="noopener">Project page</a>
    <a href="{REPO_URL}" target="_blank" rel="noopener">Code</a>
    <a href="{HF}/{MODELS_REPO}" target="_blank" rel="noopener">Models</a>
    <a href="{HF}/datasets/CristianLazoQuispe/LSP-132-pose" target="_blank" rel="noopener">LSP-132 dataset</a>
  </div>
</div>
"""

ABOUT_MD = f"""
## What this demo does

1. **Pose.** YOLOX + RTMW whole-body keypoints through [WholeBodyPose]({WBP_URL}) (ONNX Runtime, CPU),
   reduced to the 96 keypoints PocketSign reads, at about 10 frames per second. `lightweight` (default) is
   RTMPose-lite, as in the WholeBodyPose Space; `performance` is the slower extractor the WLASL100, MSASL100
   and LSA64 models were trained on. LSP-132 always uses its training extractor (Uni-Sign's pipeline).
2. **Recognition.** PocketSign returns the top-5 signs of the chosen vocabulary.
3. **Keypoint gate.** One weight per input keypoint, computed for this clip, that scales the input before
   the encoder; drawn on the mean skeleton and averaged per region. The non-dominant hand weight is low for
   one-handed signs and higher for two-handed ones (Section 4.4 of the paper).

## Models

| Model | Language | Signs | Source |
|:--|:--|--:|:--|
| WLASL100, MSASL100 (paper) | ASL | 100 | Table 2, [PocketSign-models]({HF}/{MODELS_REPO}) |
| LSA64 (paper) | Argentinian SL | 64 | Table 2, [PocketSign-models]({HF}/{MODELS_REPO}) |
| LSP-132 (paper) | Peruvian SL | 132 | Table 2, [PocketSign-models]({HF}/{MODELS_REPO}) |
| ASL Citizen 100: PocketSign (0.61M) and PocketSign-L | ASL | 100 | demo only, not in the paper; \
[PocketSign-demo-models]({HF}/{DEMO_MODELS_REPO}) |

**PocketSign-L** is the same model with more layers (6 encoder layers instead of 3, feed-forward width 1,024;
3.4M parameters): slower to train, more accurate on ASL Citizen 100.

**Signs to imitate** are skeletons drawn from our keypoints of one training clip; dictionary links go to an
external site. Uploaded videos are processed in memory and not stored.

This is a research demo, not an interpreter. Expect errors outside each corpus's recording conditions
(one signer, upper body and both hands in view) and for signs outside its vocabulary.

## Licence

Demo code Apache-2.0. PocketSign weights and skeletons CC BY-NC-SA 4.0 (non-commercial; source dataset terms
also apply). RTMW / YOLOX weights: upstream Apache-2.0, trained on non-commercial data.
"""

FOOTER_HTML = f"""
<div style="text-align:center; opacity:.7; font-size:.875rem; margin-top:12px">
PocketSign · research and non-commercial use · please cite the <a href="{PAGE_URL}#bibtex" target="_blank"
rel="noopener">paper</a> · <a href="{REPO_URL}/issues" target="_blank" rel="noopener">Report an issue</a>
</div>
"""

DEFAULT_GLOSS = "book"


def build_demo():
    import gradio as gr

    theme = gr.themes.Soft(primary_hue="sky", secondary_hue="blue")
    with gr.Blocks(title="PocketSign", theme=theme, css=CSS) as demo:
        gr.HTML(HEADER_HTML)
        with gr.Tabs():
            with gr.Tab("Recognise"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=320):
                        video = gr.Video(label="Sign video (one sign)", sources=["upload", "webcam"],
                                         height=380, include_audio=False)
                        with gr.Group():
                            model = gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="Model (vocabulary)")
                            info = gr.Markdown(model_note(DEFAULT_MODEL), padding=True)
                        with gr.Accordion("Pose estimator", open=False):
                            mode = gr.Dropdown(POSE_MODES, value=DEFAULT_POSE_MODE, label="Mode",
                                               info="lightweight (default): RTMPose-lite, as in the WholeBodyPose "
                                                    "Space, fastest on CPU. performance: the training extractor, "
                                                    "slower. LSP-132 always uses lightweight.")
                        run = gr.Button("Recognise", variant="primary", size="lg")
                        ex, ex_labels = example_videos()
                        if ex:
                            gr.Examples(ex, inputs=[video, model, mode], label="Examples (sign shown in each label)",
                                        example_labels=ex_labels, cache_examples=False)
                    with gr.Column(scale=1, min_width=320):
                        top5 = gr.Label(num_top_classes=5, label="Top-5 signs", show_heading=False)
                        summary = gr.Markdown(elem_classes="summary")
                        gate = gr.Image(label="Keypoint gate on the skeleton", type="numpy", format="png",
                                        interactive=False)
                        with gr.Accordion("Details", open=False):
                            details = gr.Markdown()
            with gr.Tab("Signs to imitate"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=320):
                        with gr.Group():
                            sk_model = gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="Model (vocabulary)")
                            gloss = gr.Dropdown(model_glosses(DEFAULT_MODEL), value=DEFAULT_GLOSS, label="Sign")
                        show = gr.Button("Show skeleton", variant="primary", size="lg")
                        sign_note = gr.Markdown()
                    with gr.Column(scale=1, min_width=320):
                        skeleton = gr.Image(label="Skeleton (one training clip)", type="filepath",
                                            interactive=False, height=380)
            with gr.Tab("About"):
                gr.Markdown(ABOUT_MD, elem_classes="about")
        gr.HTML(FOOTER_HTML)

        model.change(model_note, inputs=model, outputs=info)
        sk_model.change(lambda key: gr.update(choices=model_glosses(key), value=None), inputs=sk_model,
                        outputs=gloss)
        run.click(recognise, inputs=[video, model, mode], outputs=[top5, gate, summary, details],
                  api_name="recognise", concurrency_limit=1)
        show.click(imitate, inputs=[sk_model, gloss], outputs=[skeleton, sign_note], api_name="imitate")
        demo.load(imitate, inputs=[sk_model, gloss], outputs=[skeleton, sign_note])
    return demo


if __name__ == "__main__":
    pose96.download_pose_weights()
    build_demo().queue(max_size=8).launch(show_error=True)
