"""The 96-keypoint layout and its mapping from the 133-point COCO-WholeBody layout of RTMPose.

Keypoint order is the row order of `resources/points_96.csv`: 12 body points (11 COCO body points plus a
chest point at the shoulder midpoint), 21 left-hand, 21 right-hand and 42 face points. A clip is
`[T, 96, 2]`, flattened to `[T, 192]` so that feature `2i` is the x and `2i+1` the y of keypoint `i`.

The mapping reproduces `build_combined132_uni96.py` of the paper's code, which built the LSP-132 HDF5s
from Uni-Sign's RTMPose pickles: body by name, chest = mean of the two shoulders (COCO 5 and 6), left hand
= COCO 91..111, right hand = 112..132, face point `face-k` = COCO 23 + k (the 68-point dlib face, k in 0..67).
"""

from __future__ import annotations

import csv
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .config import POINTS_96_CSV

CHEST = "chest"
COCO_BODY = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]
REGION_NAMES = ("body", "left_hand", "right_hand", "face")


def load_points(path=POINTS_96_CSV) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def keypoint_names(path=POINTS_96_CSV) -> List[str]:
    """`<Section>_<Key>` for each of the 96 keypoints, as the dataset code names them."""
    return [f"{r['Section']}_{r['Key']}" for r in load_points(path)]


def symmetric_index(path=POINTS_96_CSV) -> np.ndarray:
    """0-based left/right mirror permutation used by the horizontal-flip augmentation."""
    return np.array([int(r["SymmetricIndex"]) - 1 for r in load_points(path)], dtype=int)


def coco133_to_96_index(path=POINTS_96_CSV) -> List[Union[int, str]]:
    """For each of the 96 keypoints, its COCO-WholeBody-133 index, or `"chest"` (shoulder midpoint)."""
    out: List[Union[int, str]] = []
    count: Dict[str, int] = {}
    for r in load_points(path):
        section, key = r["Section"], r["Key"]
        j = count.get(section, 0)
        count[section] = j + 1
        if key == "chest_middle_up":
            out.append(CHEST)
        elif section == "pose":
            out.append(COCO_BODY.index(key))
        elif section == "leftHand":
            out.append(91 + j)
        elif section == "rightHand":
            out.append(112 + j)
        else:
            out.append(23 + int(key.split("-")[1]))
    return out


COCO133_TO_96 = coco133_to_96_index()
HAND_POSITIONS = [i for i, n in enumerate(keypoint_names()) if n.startswith(("leftHand", "rightHand"))]


def coco133_to_96(
    keypoints: np.ndarray,
    scores: Optional[np.ndarray] = None,
    hand_threshold: Optional[float] = None,
) -> np.ndarray:
    """Map `[T, 133, 2]` RTMPose whole-body keypoints to the `[T, 96, 2]` layout.

    When `scores` (`[T, 133]`) and `hand_threshold` are given, each hand point whose score is below the
    threshold is set to (0, 0), as the LSP-132 files were built (threshold 0.44, Section 4.1).
    """
    kp = np.asarray(keypoints, dtype=np.float32)
    if kp.ndim != 3 or kp.shape[1] < 133 or kp.shape[2] != 2:
        raise ValueError(f"expected [T, 133, 2] keypoints, got {kp.shape}")
    out = np.zeros((kp.shape[0], 96, 2), np.float32)
    for j, i in enumerate(COCO133_TO_96):
        out[:, j] = (kp[:, 5] + kp[:, 6]) / 2 if i == CHEST else kp[:, i]
    if scores is not None and hand_threshold is not None:
        sc = np.asarray(scores, dtype=np.float32)
        hand_scores = np.stack([sc[:, COCO133_TO_96[j]] for j in HAND_POSITIONS], 1)
        hands = out[:, HAND_POSITIONS]
        hands[hand_scores < hand_threshold] = 0
        out[:, HAND_POSITIONS] = hands
    return out


def normalize_by_frame(keypoints: np.ndarray, width: float, height: float) -> np.ndarray:
    """Pixel coordinates -> [0, 1]: x / width, y / height (Section 3.1). Zeros stay zero."""
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    zero = (kp == 0).all(-1)
    kp[..., 0] /= float(width)
    kp[..., 1] /= float(height)
    kp[zero] = 0
    return kp


def region_keypoints(path=POINTS_96_CSV) -> Dict[str, np.ndarray]:
    """Keypoint indices of each body region, with each wrist counted with its hand (Section 3.3)."""
    names = keypoint_names(path)
    left = [i for i, n in enumerate(names) if n.startswith("leftHand") or n == "pose_left_wrist"]
    right = [i for i, n in enumerate(names) if n.startswith("rightHand") or n == "pose_right_wrist"]
    face = [i for i, n in enumerate(names) if n.startswith("face")]
    taken = set(left) | set(right) | set(face)
    body = [i for i in range(len(names)) if i not in taken]
    return {
        "body": np.array(body, int),
        "left_hand": np.array(left, int),
        "right_hand": np.array(right, int),
        "face": np.array(face, int),
    }


def region_features(path=POINTS_96_CSV) -> Dict[str, np.ndarray]:
    """Flattened feature indices (2i, 2i+1) of each region, for reading the 192-dim gate."""
    return {r: np.stack([2 * k, 2 * k + 1], 1).reshape(-1) for r, k in region_keypoints(path).items()}


def gate_by_region(gate: np.ndarray, regions: Sequence[str] = REGION_NAMES) -> Dict[str, float]:
    """Mean gate weight of each region for one `[192]` gate vector (or the mean of `[N, 192]`)."""
    g = np.asarray(gate, dtype=np.float64)
    if g.ndim == 2:
        g = g.mean(0)
    feats = region_features()
    return {r: float(g[feats[r]].mean()) for r in regions}


# The 135-point layout of the public pose release (Hugging Face dataset
# CristianLazoQuispe/pose-action-recognition, files `<name>_135-{Train,Val,Test}.hdf5`): the 133 COCO-WholeBody
# points of RTMPose followed by extra points, index 133 being the chest (shoulder midpoint). The 96-point
# files the paper trained on are a bit-exact column subset of it.
POSE135_TO_96 = [133 if i == CHEST else i for i in COCO133_TO_96]


def pose135_to_96(data: np.ndarray, layout: str = "T2K") -> np.ndarray:
    """Select the 96 points from a 135-point clip.

    `layout="T2K"` is the HDF5 storage layout `[T, 2, 135] -> [T, 2, 96]`; `"TK2"` is `[T, 135, 2] -> [T, 96, 2]`.
    """
    data = np.asarray(data)
    if layout == "T2K":
        return data[:, :, POSE135_TO_96]
    if layout == "TK2":
        return data[:, POSE135_TO_96, :]
    raise ValueError(f"layout must be 'T2K' or 'TK2', got {layout!r}")
