"""Temporal augmentations on `[T, K, 2]` clips. None of them reverses or shuffles frame order."""

import numpy as np
import torch


class AugmentationTemporal:
    def select_ordered_frames(self, keypoints, scale_factor: float = 0.75):
        """Keep a random, order-preserving subset of about `scale_factor` (+-0.25) of the frames."""
        if keypoints.shape[0] == 0:
            return keypoints

        scale_factor = np.random.uniform(scale_factor - 0.25, scale_factor + 0.25)
        seq_len = keypoints.shape[0]
        new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))
        selected_indices = np.sort(np.random.choice(seq_len, new_seq_len, replace=False))
        return keypoints[selected_indices]

    def select_temporal_window(self, keypoints, scale_factor: float = 0.75):
        """Keep a random contiguous window of about `scale_factor` (+-0.25) of the frames."""
        if keypoints.shape[0] == 0:
            return keypoints

        scale_factor = np.random.uniform(scale_factor - 0.25, scale_factor + 0.25)
        seq_len = keypoints.shape[0]
        try:
            new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))
            start_index = np.random.randint(0, max(0, seq_len - new_seq_len))
            augmented_keypoints = keypoints[start_index: (start_index + new_seq_len)]
        except ValueError:  # randint(0, 0): the window is the whole clip
            augmented_keypoints = keypoints
        return augmented_keypoints

    def keep_start_portion(self, keypoints):
        """Keep the first 50-100% of the frames."""
        if keypoints.shape[0] == 0:
            return keypoints

        scale_factor = np.random.uniform(0.5, 1)
        seq_len = keypoints.shape[0]
        new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))
        return keypoints[0:new_seq_len]

    def repeat_frames(self, keypoints, num_repeats: int):
        """Duplicate randomly chosen frames in place, about `num_repeats` extra frames in total."""
        T = keypoints.shape[0]
        if T == 0:
            return keypoints

        min_repeats = max(0, num_repeats - 5) + 1
        max_repeats = max(min_repeats, min_repeats + 10)
        num_repeats = np.random.randint(min_repeats, max_repeats)

        indices = np.random.randint(0, T, size=(num_repeats,))
        indices = sorted(list(indices) + list(range(T)))
        return keypoints[indices]

    def repeat_first_last_frame(self, keypoints, num_repeats, first=True):
        """Repeat the first (or last) frame a random number of times below `num_repeats`."""
        if keypoints.shape[0] == 0:
            return keypoints

        n = np.random.randint(0, num_repeats)
        if first:
            indices = [0] * n + list(range(keypoints.shape[0]))
        else:
            indices = list(range(keypoints.shape[0])) + [keypoints.shape[0] - 1] * n
        return keypoints[indices]

    def temporal_scale(self, keypoints, scale_factor, max_seq_len=64, jitter=0.3):
        """Linearly resample to `scale_factor` (+-`jitter`) times the length, capped at `max_seq_len` frames."""
        if keypoints.shape[0] == 0:
            return keypoints

        scale_factor = np.random.uniform(scale_factor - jitter, scale_factor + jitter)
        seq_len = keypoints.shape[0]
        new_seq_len = int(seq_len * scale_factor)
        new_seq_len = min(max(1, new_seq_len), max_seq_len)

        try:
            keypoints_interp = torch.nn.functional.interpolate(
                keypoints.permute(1, 2, 0),  # [K, 2, T]
                size=new_seq_len,
                mode="linear",
                align_corners=True,
            ).permute(2, 0, 1)  # [T', K, 2]
        except Exception as e:
            print(f"Interpolation failed: {e}")
            keypoints_interp = keypoints

        return keypoints_interp

    def temporal_shift(self, keypoints, shift_factor, backward=False):
        """Drop about `shift_factor` (+-0.1) of the frames from the start (or, if `backward`, the end)."""
        if keypoints.shape[0] == 0:
            return keypoints

        shift_factor = np.random.uniform(shift_factor - 0.1, shift_factor + 0.1)
        seq_len = keypoints.shape[0]
        shift_amount = int(seq_len * shift_factor)
        if len(keypoints) < (shift_amount * 2):
            return keypoints
        if backward:
            return keypoints[:-shift_amount]
        return keypoints[shift_amount:]
