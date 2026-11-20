"""Evaluation-time preprocessing of one clip, identical to what the dataset does without augmentation.

`SignertDataset` applies, to every clip of every split: the hand filter (threshold 0.25), the zero filter
(0.75), the motion filter (0.0005), then subtracts 0.5. The collate step flattens to `[T, 192]`,
truncates at 300 frames and marks all-zero frames as padding. `prepare_clip` reproduces that chain with
numpy only, so inference does not need the HDF5 / DataLoader machinery.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..keypoints import region_keypoints
from .filtering import FilteringPose

MAX_SEQ = 300
DEFAULT_FILTERS = dict(hand_threshold=0.25, zero_threshold=0.75, mov_threshold=0.0005)


def filter_clip(
    keypoints: np.ndarray,
    use_filter_hands: bool = True,
    use_filter_zeros: bool = True,
    use_filter_mov: bool = True,
    hand_threshold: float = DEFAULT_FILTERS["hand_threshold"],
    zero_threshold: float = DEFAULT_FILTERS["zero_threshold"],
    mov_threshold: float = DEFAULT_FILTERS["mov_threshold"],
) -> np.ndarray:
    """The three frame filters of the training pipeline, in the same order, on `[T, 96, 2]` in [0, 1]."""
    regions = region_keypoints()
    fp = FilteringPose(left_hand_idxs=list(regions["left_hand"]), right_hand_idxs=list(regions["right_hand"]))
    kp = np.asarray(keypoints)
    if use_filter_hands:
        kp, _ = fp.filter_frames_with_visible_hands(kp, hand_threshold)
    if use_filter_zeros:
        kp, _ = fp.filter_invalid_frames(kp, threshold=zero_threshold)
    if use_filter_mov:
        kp, _ = fp.filter_frames_by_motion(kp, motion_threshold=mov_threshold)
    return kp


def prepare_clip(keypoints: np.ndarray, apply_filters: bool = True, **filter_kw) -> Tuple[np.ndarray, np.ndarray]:
    """`[T, 96, 2]` coordinates in [0, 1] -> (`[T', 192]` float32 model input, `[T']` bool padding mask)."""
    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1:] != (96, 2):
        raise ValueError(f"expected [T, 96, 2] keypoints, got {kp.shape}")
    if len(kp) == 0:
        raise ValueError("empty clip")
    if apply_filters:
        kp = filter_clip(kp, **filter_kw)
    x = (kp - 0.5).reshape(len(kp), -1).astype(np.float32)[:MAX_SEQ]
    mask = (x == 0).all(axis=1)
    if mask.all():
        mask[0] = False
    return x, mask
