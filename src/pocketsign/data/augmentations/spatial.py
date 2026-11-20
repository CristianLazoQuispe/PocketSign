"""Spatial augmentations (the paper's `Src/datasets/augmentations/augmentations_spatial.py`).

Rotation, shear (perspective, squeeze, zoom), arm-joint rotation, region drop and horizontal flip, on
`[T, K, 2]` coordinates in [0, 1]. Behaviour unchanged; the unused `augment_shear_old` was removed.
"""

import copy
import logging
import math
import random

import cv2
import numpy as np
import torch


class AugmentationSpatial:
    def __init__(
        self, region_indices, body_section_dict, symmetric_index, device="gpu"
    ):
        self.body_section_dict = body_section_dict
        self.device = device
        self.region_indices = region_indices
        self.symmetric_index = symmetric_index

        left_arm_ids = [
            "pose_chest_middle_up",
            "pose_left_shoulder",
            "pose_left_elbow",
            "pose_left_wrist",
        ]
        right_arm_ids = [
            "pose_chest_middle_up",
            "pose_right_shoulder",
            "pose_right_elbow",
            "pose_right_wrist",
        ]

        # Keep only the joints this keypoint set actually defines. The 96-point
        # set has all four per arm and behaves exactly as before; COCO-WholeBody
        # has no chest keypoint, so its chain roots at the shoulder instead.
        # A chain shorter than two joints cannot be articulated, so the
        # augmentation disables itself rather than crashing.
        def _chain(ids):
            return [body_section_dict[_id] for _id in ids if _id in body_section_dict]

        self.ARM_IDENTIFIERS_ORDER = [_chain(left_arm_ids), _chain(right_arm_ids)]
        self.arm_augmentation_available = all(
            len(c) >= 2 for c in self.ARM_IDENTIFIERS_ORDER
        )

    def _random_pass(self, prob: float) -> bool:
        return random.random() < prob

    def _rotate_torch(self, origin, points, angle: float):
        if isinstance(origin, tuple):
            ox, oy = origin
        else:
            ox, oy = origin[:, 0].unsqueeze(1), origin[:, 1].unsqueeze(1)

        rotated = torch.zeros_like(points)  # .to(device=self.device)
        rotated[:, :, 0] = (
            ox
            + torch.cos(angle) * (points[:, :, 0] - ox)
            - torch.sin(angle) * (points[:, :, 1] - oy)
        )
        rotated[:, :, 1] = (
            oy
            + torch.sin(angle) * (points[:, :, 0] - ox)
            + torch.cos(angle) * (points[:, :, 1] - oy)
        )
        return rotated

    def augment_rotate(
        self, keypoints: torch.Tensor, angle_range: tuple, origin=(0.5, 0.5)
    ) -> torch.Tensor:
        angle = torch.tensor(math.radians(random.uniform(*angle_range)))
        return self._rotate_torch(origin, keypoints, angle)

    def augment_flip(self, keypoints: torch.Tensor):
        keypoints = keypoints[:, self.symmetric_index, :]
        keypoints[:, :, 0] = 1 - keypoints[:, :, 0]
        return keypoints

    def normalize_keypoints(self, keypoints_np):
        """Min-max normalise to [0, 1] (used by the perspective shear on out-of-range input)."""

        if keypoints_np.ndim == 2:
            keypoints_np = keypoints_np[None, ...]  # shape: (1, N, 2)

        x = keypoints_np[..., 0]
        y = keypoints_np[..., 1]

        x_min = x.min()
        x_max = x.max()
        y_min = y.min()
        y_max = y.max()

        x_range = max(x_max - x_min, 1e-5)
        y_range = max(y_max - y_min, 1e-5)

        # Normalize
        x_norm = (x - x_min) / x_range
        y_norm = (y - y_min) / y_range

        normed = np.stack([x_norm, y_norm], axis=-1)

        return normed, (x_min, x_range), (y_min, y_range)

    def augment_shear(
        self, keypoints: torch.Tensor, shear_type: str, squeeze_ratio: tuple, p=0.5
    ) -> torch.Tensor:
        src = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.float32)
        keypoints_np = keypoints.cpu().numpy().astype(np.float32)
        mini_ = np.min(keypoints_np)
        maxi_ = np.max(keypoints_np)

        if shear_type == "squeeze":
            move_l = random.uniform(*squeeze_ratio)
            move_r = random.uniform(*squeeze_ratio)

            if random.random() > p:
                dest = np.array(
                    [
                        [0 + move_l, 1],
                        [1 - move_r, 1],
                        [0 + move_l, 0],
                        [1 - move_r, 0],
                    ],
                    dtype=np.float32,
                )
            else:
                dest = np.array(
                    [
                        [0, 1 + move_l],
                        [1, 1 + move_l],
                        [0, 0 - move_r],
                        [1, 0 - move_r],
                    ],
                    dtype=np.float32,
                )

        elif shear_type == "perspective":
            mini_ = np.min(keypoints_np)
            maxi_ = np.max(keypoints_np)
            if mini_ < 0 or maxi_ > 1:
                keypoints_np, kp_min, kp_range = self.normalize_keypoints(keypoints_np)

            dest = np.array(
                [
                    [
                        0 + random.uniform(*squeeze_ratio),
                        1 + random.uniform(*squeeze_ratio),
                    ],
                    [
                        1 + random.uniform(*squeeze_ratio),
                        1 + random.uniform(*squeeze_ratio),
                    ],
                    [
                        0 + random.uniform(*squeeze_ratio),
                        0 + random.uniform(*squeeze_ratio),
                    ],
                    [
                        1 + random.uniform(*squeeze_ratio),
                        0 + random.uniform(*squeeze_ratio),
                    ],
                ],
                dtype=np.float32,
            )

        elif shear_type == "zoom":
            move_xy = random.uniform(*squeeze_ratio)

            x_max, y_max = keypoints_np[0].max(axis=0)
            x_min, y_min = keypoints_np[0].min(axis=0)

            width = x_max - x_min
            height = y_max - y_min
            size = max(width, height)
            MIN_SIZE = 0.3
            MAX_SIZE = 1

            # Avoids zoom-in if already too large
            if size >= MAX_SIZE and move_xy > 0:
                move_xy = 0.0

            # Avoids zoom-out if already too small
            if size <= MIN_SIZE and move_xy < 0:
                move_xy = 0.0

            # Also protects against overflow outside of [0, 1]
            safe_margin = 0.175
            if ((y_max) * (1 + move_xy)) > (1 + safe_margin):
                move_xy = (1 + safe_margin) / (y_max) - 1
            if ((height) * (1 + 2 * move_xy)) < MIN_SIZE:
                move_xy = ((MIN_SIZE) / (height) - 1) / 2
            dest = np.array(
                [
                    [0 - move_xy, 1 + move_xy],
                    [1 + move_xy, 1 + move_xy],
                    [0 - move_xy, 0 - move_xy],
                    [1 + move_xy, 0 - move_xy],
                ],
                dtype=np.float32,
            )
        else:
            logging.error(f"Invalid shear type: {shear_type}")
            return keypoints

        mtx = cv2.getPerspectiveTransform(src, dest)
        transformed = cv2.perspectiveTransform(keypoints_np, mtx)

        mini = np.min(transformed)
        maxi = np.max(transformed)
        mini_ = np.min(keypoints_np)
        maxi_ = np.max(keypoints_np)

        if mini < -2 or maxi > 2:
            # Skipping unstable perspective transform (possible collinearity in random dest points).
            print(f"Skipping unstable perspective transform: min {mini}, max {maxi}")
            transformed = keypoints_np

        return torch.from_numpy(transformed)  # .to(device=self.device)

    def augment_arm_joint_rotate(
        self, keypoints: torch.Tensor, prob: float, angle_range: tuple
    ) -> torch.Tensor:
        for arm in self.ARM_IDENTIFIERS_ORDER:
            for i in range(len(arm) - 1):
                origin = keypoints[:, arm[i], :]
                target_idx = [arm[i + 1]]
                if self._random_pass(prob):
                    angle = torch.tensor(math.radians(random.uniform(*angle_range)))
                    keypoints[:, target_idx, :] = self._rotate_torch(
                        origin, keypoints[:, target_idx, :], angle
                    )
        return keypoints

    def drop_random_region_from_selected(
        self, keypoints: np.ndarray, region_idx=None, region_probs=[1, 2, 0, 1]
    ) -> np.ndarray:
        if region_idx is None:
            region_probs = np.array(region_probs) / sum(region_probs)
            region_idx = random.choices(
                range(len(self.region_indices)), weights=region_probs, k=1
            )[0]
        selected = self.region_indices[region_idx]
        keypoints = copy.deepcopy(keypoints)
        keypoints[:, selected, :] = 0
        return keypoints
