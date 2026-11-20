"""Pose dataset (the paper's `Src/datasets/dataset.py`, class `SignertDataset`), behaviour unchanged.

Per clip: read `[T, 96, 2]` from the HDF5, apply the three frame filters, then (training only, when a
`transform` is given) Gaussian noise, the random non-dominant region drop (`is_right_dominant=1`), up
to `n_spatial_aug` spatial and `n_temporal_aug` temporal transforms, and finally subtract 0.5.
"""

import random
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import POINTS_96_CSV
from .augmentations import Augmentation
from .filtering import FilteringPose
from .hdf5 import get_dataset_from_hdf5


class SignertDataset(Dataset):
    """
    Custom PyTorch Dataset for loading keypoint-based gesture/action data.

    This dataset supports:
    - Augmentations (spatial/temporal)
    - Frame filtering (hands, invalids, motion)
    - Normalization to unit space
    - Imbalance-aware sampling (via augmentation factor)
    """

    def __init__(
        self,
        dataset_filename: str,
        transform=None,
        augmentations_prob: float = 0.5,
        landmarks_ref: str = str(POINTS_96_CSV),
        dict_labels_dataset=None,
        inv_dict_labels_dataset=None,
        device: str = "cuda",
        min_frames_possible: int = 5,
        args=None,
    ):
        self.device = device
        self.args = args
        self.transform = transform
        self.augmentations_prob = augmentations_prob

        # The keypoint set is selectable (the model has no input embedding: d_model must equal
        # 2 x the number of rows of landmarks_ref).
        if args is not None:
            landmarks_ref = getattr(args, "landmarks_ref", None) or landmarks_ref

        (
            self.h5file,
            self.keys,
            self.video_name,
            labels,
            encoded_labels,
            dict_labels_dataset,
            inv_dict_labels_dataset,
            body_part,
            symmetric_index,
        ) = get_dataset_from_hdf5(
            path=dataset_filename,
            landmarks_ref=landmarks_ref,
            dict_labels_dataset=dict_labels_dataset,
            inv_dict_labels_dataset=inv_dict_labels_dataset,
            use_filter_frames=False,
            min_frames_possible=min_frames_possible,
        )

        self.body_section_dict = self.get_keypoints_index(body_part)
        self.labels = encoded_labels
        self.text_labels = list(labels)
        self.dict_labels_dataset = dict_labels_dataset
        self.inv_dict_labels_dataset = inv_dict_labels_dataset

        self.label_freq = Counter(self.labels)
        max_frequency = max(self.label_freq.values())
        self.ratios = {
            label: int(max_frequency / count + 0.5)
            for label, count in self.label_freq.items()
        }

        # Label-to-index mapping
        self.labels_ids = {}
        for idx, label in enumerate(self.labels):
            self.labels_ids.setdefault(label, []).append(idx)

        print("len(self.labels):", len(self.labels))
        # Index setup for region-based dropout
        body_dict = self.body_section_dict
        self.left_hand_idxs = [
            body_dict[k]
            for k in body_dict
            if k.startswith("leftHand") or k == "pose_left_wrist"
        ]
        self.right_hand_idxs = [
            body_dict[k]
            for k in body_dict
            if k.startswith("rightHand") or k == "pose_right_wrist"
        ]
        self.face_idxs = [body_dict[k] for k in body_dict if k.startswith("face")]
        self.pose_indices = list(
            set(list(range(len(body_dict))))
            - set(self.left_hand_idxs + self.right_hand_idxs + self.face_idxs)
        )

        self.region_indices = [
            self.pose_indices,
            self.left_hand_idxs,
            self.right_hand_idxs,
            self.face_idxs,
        ]

        # Augmentations & preprocessing
        self.augmentation = Augmentation(
            self.region_indices,
            self.body_section_dict,
            symmetric_index=symmetric_index,
            device=self.device,
            allow_flip=not args.is_right_dominant,  # flip only when no hand is assumed dominant
            allow_region_drop=bool(getattr(args, "use_region_drop", 1)),
            # --use_flip=0: drop the flip but keep the pool the same size, so the
            # other transforms are drawn exactly as often as with flip on.
            flip_placeholder=(not args.is_right_dominant) and not bool(getattr(args, "use_flip", 1)),
        )
        self.filtering_pose = FilteringPose(
            left_hand_idxs=self.left_hand_idxs, right_hand_idxs=self.right_hand_idxs
        )

        self.n_spatial_func = len(self.augmentation.spatial_augmentations.keys())
        self.n_temporal_func = len(self.augmentation.temporal_augmentations.keys())
        self.n_spatial_aug = int(self.args.n_spatial_aug)
        self.n_temporal_aug = int(self.args.n_temporal_aug)

    def get_keypoints_index(self, body_part):
        section_dict = {part: idx for idx, part in enumerate(body_part)}
        return section_dict

    def __filtering(self, keypoints_instance):
        if self.args.use_filter_hands:
            keypoints_instance, _ = (
                self.filtering_pose.filter_frames_with_visible_hands(
                    keypoints_instance, self.args.hand_threshold
                )
            )
        if self.args.use_filter_zeros:
            keypoints_instance, _ = self.filtering_pose.filter_invalid_frames(
                keypoints_instance, threshold=self.args.zero_threshold
            )
        if self.args.use_filter_mov:
            keypoints_instance, _ = self.filtering_pose.filter_frames_by_motion(
                keypoints_instance, motion_threshold=self.args.mov_threshold
            )
        return keypoints_instance

    def __getsingleitem(self, idx):

        key = self.keys[idx]
        entry = self.h5file[key]
        keypoints_instance = np.transpose(
            np.array(entry["data"]), (0, 2, 1)
        )  # [T, V, 2]

        label = torch.tensor([self.labels[idx]], dtype=torch.long)
        video_name = self.video_name[idx].decode("utf-8") + "-" + self.text_labels[idx]

        # Optional filters
        keypoints_instance = self.__filtering(keypoints_instance)

        keypoints_instance = torch.from_numpy(keypoints_instance)

        # Apply transforms & augmentations
        if self.transform:
            keypoints_instance = self.transform(keypoints_instance)

            # use_region_drop switches the drop off independently of is_right_dominant
            # (which also controls the horizontal flip).
            if self.args.is_right_dominant and getattr(self.args, "use_region_drop", 1):
                if random.random() > 0.5:
                    # drop a region at random, never the dominant (right) hand
                    keypoints_instance = self.augmentation.aug_spatial.drop_random_region_from_selected(
                        keypoints_instance, region_probs=[1, 2, 0, 1]
                    )

            if self.n_spatial_aug > 0:
                if random.random() > 0.5:
                    for aug_id in random.sample(range(self.n_spatial_func), self.n_spatial_aug):
                        keypoints_instance = self.augmentation.apply_spatial(
                            aug_id, keypoints_instance
                        )
            if self.n_temporal_aug > 0:
                if random.random() > 0.5:
                    for aug_id in random.sample(range(self.n_temporal_func), self.n_temporal_aug):
                        keypoints_instance = self.augmentation.apply_temporal(
                            aug_id, keypoints_instance
                        )

        keypoints_instance -= 0.5  # Center around 0
        return keypoints_instance, label, video_name

    def __getitem__(self, idx):
        keypoints_instance, label, video_name = self.__getsingleitem(idx)
        return keypoints_instance, label, video_name, [idx]

    def __len__(self):
        return len(self.labels)

    def clip_lengths(self):
        """
        Raw frame count of every clip, in dataset order.

        Read straight from the HDF5 without decoding the keypoints, so it is
        cheap. Used by LengthBucketBatchSampler to group similar lengths and
        keep batches from being stretched by one long clip.
        """
        return [int(self.h5file[k]["data"].shape[0]) for k in self.keys]


PoseDataset = SignertDataset
