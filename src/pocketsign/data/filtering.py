"""Frame filters applied to every clip of every split.

Run in this order on the raw `[T, 96, 2]` coordinates in [0, 1], before augmentation and centring:
frames with no visible hand, frames with mostly zero keypoints, near-static frames. Each filter keeps at
least two frames.
"""

import numpy as np


class FilteringPose:
    def __init__(self, left_hand_idxs=None, right_hand_idxs=None):
        self.left_hand_idxs = left_hand_idxs
        self.right_hand_idxs = right_hand_idxs

    def filter_invalid_frames(self, seq_keypoints: np.ndarray, threshold: float = 0.7):
        """Drop frames whose ratio of zero keypoints is >= `threshold`; returns (frames, valid mask)."""
        is_zero = np.all(seq_keypoints <= 0, axis=-1)  # shape: [T, K]
        zero_ratio = np.mean(is_zero, axis=1)  # shape: [T]
        valid_mask = zero_ratio < threshold
        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) == 0:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.array([True, True] + [False] * (len(seq_keypoints) - 2))
        return filtered_frames, valid_mask

    def filter_frames_by_motion(
        self, seq_keypoints: np.ndarray, motion_threshold: float = 1.0
    ):
        """Keep frames whose mean keypoint displacement from the previous frame exceeds `motion_threshold`."""
        T = seq_keypoints.shape[0]
        if T < 2:
            return seq_keypoints, np.array([True] * T)

        diffs = seq_keypoints[1:] - seq_keypoints[:-1]  # [T-1, K, 2]
        distances = np.linalg.norm(diffs, axis=-1)  # [T-1, K]
        avg_motion = np.mean(distances, axis=1)  # [T-1]

        motion_mask = avg_motion > motion_threshold  # [T-1]
        valid_mask = np.zeros(T, dtype=bool)
        valid_mask[1:] = motion_mask

        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) < 2:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.zeros(T, dtype=bool)
            valid_mask[:2] = True

        return filtered_frames, valid_mask

    def filter_frames_with_visible_hands(
        self, seq_keypoints: np.ndarray, hand_threshold: float = 0.01
    ):
        """Keep frames where at least one hand has mean absolute coordinate above `hand_threshold`."""
        if self.left_hand_idxs is None or self.right_hand_idxs is None:
            raise ValueError("Left and right hand keypoint indices must be provided.")

        T = seq_keypoints.shape[0]
        left_hand = seq_keypoints[:, self.left_hand_idxs]  # [T, num_left, 2]
        right_hand = seq_keypoints[:, self.right_hand_idxs]  # [T, num_right, 2]

        mag_left = np.abs(left_hand).mean(axis=(1, 2))  # [T]
        mag_right = np.abs(right_hand).mean(axis=(1, 2))  # [T]

        left_valid = mag_left > hand_threshold
        right_valid = mag_right > hand_threshold
        valid_mask = left_valid | right_valid

        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) < 2:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.zeros(T, dtype=bool)
            valid_mask[:2] = True

        return filtered_frames, valid_mask
