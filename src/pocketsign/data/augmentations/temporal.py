"""Temporal augmentations (the paper's `Src/datasets/augmentations/augmentations_temporal.py`).

Every transform keeps frame order: none reverses or shuffles time. Behaviour unchanged.
"""

import numpy as np
import torch


class AugmentationTemporal:
    def __init__(self):
        # This is the maximum sequence length for training due our GPU memory constraints
        self.MAX_SEQ_TRAINING = 300

    def select_ordered_frames(self, keypoints, scale_factor: float = 0.75):
        """
        Selects a random subset of frames from the keypoints sequence, ensuring the order is maintained.
        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V] where T
                                      is the sequence length, C is the number of channels,
                                      and V is the number of keypoints.
            scale_factor (float): Factor to scale the sequence length. A value of 0.75 means
                                  the new sequence length will be 75% of the original length.
        Returns:
            torch.Tensor: A tensor containing the selected frames of keypoints."""
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        scale_factor = np.random.uniform(scale_factor - 0.25, scale_factor + 0.25)
        seq_len = keypoints.shape[0]

        try:
            new_seq_len = min(
                seq_len, max(1, int(seq_len * scale_factor))
            )  # at least 1 frame
            selected_indices = np.sort(
                np.random.choice(seq_len, new_seq_len, replace=False)
            )  # sorted indices
            augmented_keypoints = keypoints[selected_indices]
        except Exception:
            augmented_keypoints = keypoints

        return augmented_keypoints

    def select_temporal_window(self, keypoints, scale_factor: float = 0.75):
        """
        Selects a random temporal window from the keypoints sequence.
        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V] where T is the sequence length,
                                      C is the number of channels, and V is the number of key
            scale_factor (float): Factor to scale the sequence length. A value of 0.75 means
                                  the new sequence length will be 75% of the original length.
        Returns:
            torch.Tensor: A tensor containing the selected temporal window of keypoints."""
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        scale_factor = np.random.uniform(scale_factor - 0.25, scale_factor + 0.25)
        seq_len = keypoints.shape[0]
        try:
            new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))
            start_index = np.random.randint(0, max(0, seq_len - new_seq_len))
            augmented_keypoints = keypoints[start_index: (start_index + new_seq_len)]
        except BaseException:
            augmented_keypoints = keypoints
        return augmented_keypoints

    def keep_start_portion(self, keypoints):
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        scale_factor = np.random.uniform(0.5, 1)
        seq_len = keypoints.shape[0]
        try:
            new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))
            augmented_keypoints = keypoints[0:(new_seq_len)]
        except BaseException:
            augmented_keypoints = keypoints
        return augmented_keypoints

    def repeat_frames(self, keypoints, num_repeats: int):
        """ Repeats random frames in the sequence to increase temporal resolution.
        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V] where T is the sequence length,
                                      C is the number of channels, and V is the number of keypoints.
            num_repeats (int): Number of frames to repeat in the sequence.
        Returns:
            torch.Tensor: A tensor containing the augmented keypoints with repeated frames.
        """
        T = keypoints.shape[0]
        if T == 0:
            return keypoints

        min_repeats = max(0, num_repeats - 5)+1
        max_repeats = max(min_repeats, min_repeats + 10)

        num_repeats = np.random.randint(min_repeats, max_repeats)

        indices = np.random.randint(0, T, size=(num_repeats,))
        indices = sorted(list(indices) + list(range(T)))

        return keypoints[indices]

    def repeat_first_last_frame(self, keypoints, num_repeats, first=True):
        """ Repeats the first or last frame of the sequence a specified number of times.
        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V] where T is the sequence length,
                                      C is the number of channels, and V is the number of keypoints.
            num_repeats (int): Number of times to repeat the first or last frame.
            first (bool): If True, repeat the first frame; if False, repeat the last frame.
        Returns:
            torch.Tensor: A tensor containing the augmented keypoints with repeated frames.
        """
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        n = np.random.randint(0, num_repeats)
        if first:
            indices = [0] * n + list(range(keypoints.shape[0]))
        else:
            indices = list(range(keypoints.shape[0])) + [keypoints.shape[0] - 1] * n

        try:
            augmented_keypoints = keypoints[indices]
        except IndexError:
            # Fallback in case of invalid index (shouldn’t happen with check above)
            augmented_keypoints = keypoints

        return augmented_keypoints

    def temporal_scale(self, keypoints, scale_factor, max_seq_len=64, jitter=0.3):
        """
        Interpolates (scales up/down) a sequence of keypoints over time.

        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V]
            scale_factor (float): Desired scale factor for sequence length
            max_seq_len (int): Maximum allowed output length
            jitter (float): Random jitter applied to the scale factor ±jitter

        Returns:
            torch.Tensor: Rescaled keypoints of shape [T', C, V]
        """
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        # Apply random jitter to the scale factor
        scale_factor = np.random.uniform(scale_factor - jitter, scale_factor + jitter)

        seq_len = keypoints.shape[0]
        new_seq_len = int(seq_len * scale_factor)
        new_seq_len = min(max(1, new_seq_len), max_seq_len)

        try:
            # Interpolation requires [N, C, L] -> here: [C, V, T]
            keypoints_interp = torch.nn.functional.interpolate(
                keypoints.permute(1, 2, 0),  # [C, V, T]
                size=new_seq_len,
                mode="linear",
                align_corners=True,
            ).permute(
                2, 0, 1
            )  # [T', C, V]
        except Exception as e:
            print(f"Interpolation failed: {e}")
            keypoints_interp = keypoints

        return keypoints_interp

    def temporal_shift(self, keypoints, shift_factor, backward=False):
        """
        Shifts the sequence of keypoints forward or backward by a random amount.
        Args:
            keypoints (torch.Tensor): Tensor of shape [T, C, V] where T is the sequence length,
                                      C is the number of channels, and V is the number of keypoints.
            shift_factor (float): Factor to determine the amount of shift. A value of 0.1 means
                                  the new sequence length will be 90% of the original length.
            backward (bool): If True, shifts backward; if False, shifts forward.
        Returns:
            torch.Tensor: A tensor containing the shifted keypoints."""
        if keypoints.shape[0] == 0:
            return keypoints  # Return as-is if sequence is empty

        shift_factor = np.random.uniform(shift_factor - 0.1, shift_factor + 0.1)
        seq_len = keypoints.shape[0]
        shift_amount = int(seq_len * shift_factor)
        if len(keypoints) < (shift_amount * 2):
            return keypoints
        try:
            if backward:
                shifted_keypoints = keypoints[:-shift_amount]
            else:
                shifted_keypoints = keypoints[shift_amount:]
        except BaseException:
            shifted_keypoints = keypoints
        return shifted_keypoints
