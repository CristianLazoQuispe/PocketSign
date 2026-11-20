"""Video -> the 96-keypoint input PocketSign reads, for the demo.

PocketSign keeps 96 of the 133 COCO-WholeBody keypoints of RTMW: 12 body points (11 COCO body
points plus a chest point at the shoulder midpoint), 21 per hand and 42 face points (lips, eyes,
eyebrows), in the row order of `points_96.csv`. Coordinates are divided by the frame width / height.

Pose comes from the WholeBodyPose package (YOLOX + RTMW on ONNX Runtime, `build_pose_model`). The
corpora come from two extraction pipelines (Section 4.1), and the demo follows the one each model was
trained on:

* `wholebodypose` (WLASL100, MSASL100, LSA64): the `icmv2025` keypoints of WholeBodyPose
  (Lazo-Quispe et al., ICMV 2025): mode 'performance', RGB frames, score threshold 2.5 with limb-chain
  noise filtering; every point below the threshold is set to (0, 0).
* `unisign` (LSP-132): Uni-Sign's extraction (`demo/pose_extraction.py`): mode 'lightweight', BGR
  frames; only hand points scoring below 0.44 are set to (0, 0).

Then the evaluation loader's preprocessing (`preprocess`): drop frames without a visible hand (0.25),
frames with >= 75% missing points and frames without motion (0.0005); subtract 0.5; flatten to
`[T, 192]` interleaved (x0, y0, x1, y1, ...); keep at most 300 frames.

NumPy only at import time: WholeBodyPose / onnxruntime / OpenCV are imported inside the functions.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS_CSV = HERE / "points_96.csv"
CONNECTIONS_CSV = HERE / "connections_96.csv"

# --- the 96-point layout ----------------------------------------------------------------------------

_COCO_BODY = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
              "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
CHEST = -1


def _load_points():
    with open(POINTS_CSV, newline="") as f:
        return list(csv.DictReader(f))


POINTS = _load_points()
NAMES = [f"{r['Section']}_{r['Key']}" for r in POINTS]


def _coco_index():
    out, count = [], {}
    for r in POINTS:
        sec, key = r["Section"], r["Key"]
        j = count.get(sec, 0)
        count[sec] = j + 1
        if key == "chest_middle_up":
            out.append(CHEST)
        elif sec == "pose":
            out.append(_COCO_BODY.index(key))
        elif sec == "leftHand":
            out.append(91 + j)
        elif sec == "rightHand":
            out.append(112 + j)
        else:
            out.append(23 + int(key.split("-")[1]))
    return out


COCO_INDEX_96 = _coco_index()
HAND_POS = [i for i, n in enumerate(NAMES) if n.startswith(("leftHand", "rightHand"))]
LEFT_HAND_96 = [i for i, n in enumerate(NAMES) if n.startswith("leftHand") or n == "pose_left_wrist"]
RIGHT_HAND_96 = [i for i, n in enumerate(NAMES) if n.startswith("rightHand") or n == "pose_right_wrist"]
FACE_96 = [i for i, n in enumerate(NAMES) if n.startswith("face")]
BODY_96 = [i for i in range(96) if i not in set(LEFT_HAND_96) | set(RIGHT_HAND_96) | set(FACE_96)]
REGIONS = {"body": BODY_96, "non-dominant (left) hand": LEFT_HAND_96,
           "dominant (right) hand": RIGHT_HAND_96, "face": FACE_96}


def connections():
    """Skeleton edges as 0-based (i, j) pairs."""
    with open(CONNECTIONS_CSV, newline="") as f:
        return [(int(r["origin"]) - 1, int(r["target"]) - 1) for r in csv.DictReader(f)]


def coco_to_96(kp133):
    """`[T, 133, 2]` (already in frame units, missing = 0) -> `[T, 96, 2]`."""
    kp = np.asarray(kp133, dtype=np.float64)
    out = np.zeros((kp.shape[0], 96, 2))
    for j, i in enumerate(COCO_INDEX_96):
        out[:, j] = (kp[:, 5] + kp[:, 6]) / 2 if i == CHEST else kp[:, i]
    return out


# --- pipeline 1: WholeBodyPose (WLASL100, MSASL100, LSA64) -------------------------------------------

# Score threshold per pose mode: 2.5 is the training threshold (performance); the others approximate its mask.
KPT_THR_BY_MODE = {"performance": 2.5, "balanced": 0.35, "lightweight": 0.35}  # 0.35: WholeBodyPose default
_FOOT_LEFT = ([11, 13, 15], range(17, 20), [15])
_FOOT_RIGHT = ([12, 14, 16], range(20, 23), [16])
_HAND_RIGHT = ([6, 8, 10, 112], range(112, 133), [10])
_HAND_LEFT = ([5, 7, 9, 91], range(91, 112), [9])


def threshold_wholebody(keypoints, scores, kpt_thr):
    """One person, one frame: a limb whose chain is not fully confident is dropped as a whole, then
    every keypoint scoring below `kpt_thr` is set to (0, 0)."""
    kp = np.array(keypoints, dtype=np.float64, copy=True)
    sc = np.array(scores, dtype=np.float64, copy=True)
    for ids, body, remove in (_FOOT_LEFT, _FOOT_RIGHT, _HAND_RIGHT, _HAND_LEFT):
        if int(np.sum(sc[ids] > kpt_thr)) != len(ids):
            sc[list(body)] = 0
            sc[remove] = 0
    kp[sc < kpt_thr] = 0
    return kp


# --- pipeline 2: Uni-Sign extraction (LSP-132) ---------------------------------------------------------

UNISIGN_HAND_THR = 0.44


# --- dataloader preprocessing ---------------------------------------------------------------------------

HAND_THRESHOLD, ZERO_THRESHOLD, MOTION_THRESHOLD, MAX_FRAMES = 0.25, 0.75, 0.0005, 300


def _keep_two(n, mask):
    if int(mask.sum()) < 2:
        mask = np.zeros(n, dtype=bool)
        mask[:2] = True
    return mask


def preprocess(points96, max_frames: int = MAX_FRAMES):
    """`[T, 96, 2]` (frame units, missing = 0) -> `(x [T', 192] float32, kept frame indices [T'])`."""
    seq = np.asarray(points96, dtype=np.float64)
    if seq.ndim != 3 or seq.shape[1:] != (96, 2) or len(seq) == 0:
        raise ValueError(f"expected a non-empty [T, 96, 2] clip; got {seq.shape}")
    keep = np.arange(len(seq))
    # 1. frames where either hand block (with its wrist) is visible
    left = np.abs(seq[:, LEFT_HAND_96]).mean(axis=(1, 2)) > HAND_THRESHOLD
    right = np.abs(seq[:, RIGHT_HAND_96]).mean(axis=(1, 2)) > HAND_THRESHOLD
    m = _keep_two(len(seq), left | right)
    seq, keep = seq[m], keep[m]
    # 2. frames with fewer than 75% missing points
    m = np.all(seq <= 0, axis=-1).mean(axis=1) < ZERO_THRESHOLD
    if not m.any():
        m = np.zeros(len(seq), dtype=bool)
        m[:2] = True
    seq, keep = seq[m], keep[m]
    # 3. frames that moved
    if len(seq) >= 2:
        motion = np.linalg.norm(seq[1:] - seq[:-1], axis=-1).mean(axis=1)
        m = np.zeros(len(seq), dtype=bool)
        m[1:] = motion > MOTION_THRESHOLD
        m = _keep_two(len(seq), m)
        seq, keep = seq[m], keep[m]
    x = (seq - 0.5).reshape(len(seq), 192)[:max_frames].astype(np.float32)
    return x, keep[:max_frames]


# --- video -> 96 points ---------------------------------------------------------------------------------

POSE_MODES = ("performance", "balanced", "lightweight")
# WholeBodyPose weight keys (detector, pose) of each mode.
POSE_WEIGHTS = {"performance": ("yolox_m", "rtmw_x_384"), "balanced": ("yolox_m", "rtmw_x_256"),
                "lightweight": ("yolox_tiny", "rtmw_l_256")}


def build_pose_model(mode: str = "performance", device: str = "cpu"):
    """WholeBodyPose YOLOX + RTMW of `mode`, returning raw `(keypoints [N, 133, 2], scores [N, 133])`.

    `legacy_rgb_input=True` feeds each frame to RTMW unchanged, so `estimate_video` controls the colour
    order (RGB for `wholebodypose`, as in the `icmv2025` preset; BGR for `unisign`).
    """
    from wholebodypose.models.rtmpose.model import RTMPoseModel

    if mode not in POSE_MODES:
        raise ValueError(f"mode must be one of {POSE_MODES}, got {mode!r}")
    return RTMPoseModel(device=device, mode=mode, legacy_rgb_input=True, verbose=False)


def download_pose_weights(modes=POSE_MODES):
    """Fetch the weights of `modes` into the WholeBodyPose cache (a no-op when present)."""
    from wholebodypose.weights import get_weight

    for key in sorted({k for m in modes for k in POSE_WEIGHTS[m]}):
        get_weight(key, verbose=False)


def estimate_video(path, pipeline: str, model, mode: str, max_frames=None, step: int = 1):
    """Run a pose model (`build_pose_model`) on every frame of `path`.

    `pipeline` is 'wholebodypose' or 'unisign'; `mode` names the pose mode of `model` (it selects the
    WholeBodyPose score threshold). The first detected person is used; a frame without a person gives
    all-zero keypoints. `step` > 1 keeps every `step`-th frame. Returns `(points96 [T, 96, 2], meta)`.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames, width, height, index = [], 0, 0, -1
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        index += 1
        if index % step:
            continue
        height, width = frame.shape[:2]
        if pipeline == "wholebodypose":
            kps, scs = model(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # WholeBodyPose fed RGB frames
        else:
            kps, scs = model(frame)  # Uni-Sign fed BGR frames
        kps, scs = np.asarray(kps), np.asarray(scs)
        if kps.ndim == 3 and kps.shape[0] > 0:
            kp, sc = kps[0, :133].astype(np.float64), scs[0, :133].astype(np.float64)
            if pipeline == "wholebodypose":
                kp = threshold_wholebody(kp, sc, KPT_THR_BY_MODE[mode])
            else:
                kp = kp.copy()
                hand_ids = [COCO_INDEX_96[j] for j in HAND_POS]
                low = [i for i in hand_ids if sc[i] < UNISIGN_HAND_THR]
                kp[low] = 0
            kp = kp / np.array([width, height], dtype=np.float64)
        else:
            kp = np.zeros((133, 2))
        frames.append(kp)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    meta = {"width": width, "height": height, "fps": fps, "n_frames": len(frames), "step": step,
            "pipeline": pipeline, "mode": mode}
    return coco_to_96(np.stack(frames)), meta
