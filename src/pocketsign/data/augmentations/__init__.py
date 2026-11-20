"""Augmentation dispatcher (the paper's `Src/datasets/augmentations/augmentations_torch.py`).

Two integer-keyed pools: up to 7 spatial transforms (rotate, perspective, squeeze, arm-joint rotation,
zoom, region drop, flip) and 10 temporal ones. The dataset draws `n_spatial_aug` / `n_temporal_aug` ids
without replacement, each family gated at p = 0.5. With `is_right_dominant=1` the flip is not in the pool.
"""

import torch

from .spatial import AugmentationSpatial
from .temporal import AugmentationTemporal


class Augmentation:
    def __init__(
        self, region_indices, body_section_dict, symmetric_index, device="gpu",
        allow_flip=True, allow_region_drop=True, flip_placeholder=False
    ):
        self.aug_spatial = AugmentationSpatial(
            region_indices, body_section_dict, symmetric_index, device
        )
        self.aug_temporal = AugmentationTemporal()
        self.device = device

        # Spatial augmentations.
        #
        # Built as a list so the indices stay contiguous: dataset.py draws with
        # random.sample(range(len(spatial_augmentations)), n_spatial_aug), so a
        # gap in the keys would silently turn one draw into a no-op.
        #
        # allow_region_drop=False removes the drop from this pool as well as
        # from the explicit block in dataset.py. Without it, --use_region_drop=0
        # still dropped a region on a quarter of samples through this pool, and
        # the left hand five times more often than the right -- which is exactly
        # the bias that switch exists to remove.
        spatial = [
            self._rotate,
            self._shear_perspective,
            self._shear_squeeze,
            self._arm_joint_rotate,
            self._zoom,
        ]
        if bool(allow_region_drop) is True:
            spatial.append(self._drop_random_region)
        if bool(flip_placeholder) is True:
            # flip-only ablation: an identity in the flip's slot keeps the draw
            # rate of every other transform identical to the flip-on recipe
            spatial.append(self._identity)
        elif bool(allow_flip) is True:
            spatial.append(self._flip)
        self.spatial_augmentations = dict(enumerate(spatial))

        # Temporal augmentations
        self.temporal_augmentations = {
            0: self._repeat_frames,
            1: self._repeat_first_frame,
            2: self._repeat_last_frame,
            3: self._scale_up,
            4: self._scale_down,
            5: self._shift_forward,
            6: self._shift_backward,
            7: self._select_temporal_window,
            8: self._select_ordered,
            9: self._keep_start_portion,
        }

    # --------- SPATIAL FUNCTIONS ----------
    def _rotate(self, x):
        return self.aug_spatial.augment_rotate(x, angle_range=(-15, 15))

    def _shear_perspective(self, x):
        return self.aug_spatial.augment_shear(
            x, shear_type="perspective", squeeze_ratio=(-0.25, 0.25)
        )

    def _shear_squeeze(self, x):
        return self.aug_spatial.augment_shear(
            x, shear_type="squeeze", squeeze_ratio=(0.25, -0.25)
        )

    def _arm_joint_rotate(self, x):
        return self.aug_spatial.augment_arm_joint_rotate(
            x, prob=0.75, angle_range=(-10, 10)
        )

    def _zoom(self, x):
        return self.aug_spatial.augment_shear(
            x, shear_type="zoom", squeeze_ratio=(-0.25, 0.25)
        )

    def _drop_random_region(self, x):
        return self.aug_spatial.drop_random_region_from_selected(
            x, region_probs=[0.2, 0.5, 0.1, 0.2]
        )

    def _flip(self, x):
        return self.aug_spatial.augment_flip(x)

    def _identity(self, x):
        return x

    # --------- TEMPORAL FUNCTIONS ----------
    def _repeat_frames(self, x):
        return self.aug_temporal.repeat_frames(x, num_repeats=20)

    def _repeat_first_frame(self, x):
        return self.aug_temporal.repeat_first_last_frame(x, num_repeats=20, first=True)

    def _repeat_last_frame(self, x):
        return self.aug_temporal.repeat_first_last_frame(x, num_repeats=20, first=False)

    def _scale_up(self, x):
        return self.aug_temporal.temporal_scale(x, scale_factor=1.25)

    def _scale_down(self, x):
        return self.aug_temporal.temporal_scale(x, scale_factor=0.75)

    def _shift_forward(self, x):
        return self.aug_temporal.temporal_shift(x, shift_factor=0.2, backward=False)

    def _shift_backward(self, x):
        return self.aug_temporal.temporal_shift(x, shift_factor=0.2, backward=True)

    def _select_temporal_window(self, x):
        return self.aug_temporal.select_temporal_window(x, scale_factor=0.75)

    def _select_ordered(self, x):
        return self.aug_temporal.select_ordered_frames(x, scale_factor=0.75)

    def _keep_start_portion(self, x):
        return self.aug_temporal.keep_start_portion(x)

    # --------- APPLY METHODS ----------
    def apply_spatial(
        self, selected_aug: int, keypoints_instance_original: torch.Tensor
    ) -> torch.Tensor:
        func = self.spatial_augmentations.get(selected_aug, lambda x: x)
        return func(keypoints_instance_original)

    def apply_temporal(
        self, selected_aug: int, keypoints_instance_original: torch.Tensor
    ) -> torch.Tensor:
        func = self.temporal_augmentations.get(selected_aug, lambda x: x)
        return func(keypoints_instance_original)

