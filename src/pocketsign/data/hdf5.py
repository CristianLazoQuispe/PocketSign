"""HDF5 access and label encoding (the paper's `Src/datasets/data_utils.py`).

Each split file holds one group per clip with `data` `[T, 2, K]` (x/y rows, keypoints in the order of the
landmarks CSV), `label` (bytes) and `video_name` (bytes). Labels are encoded by sorting the training
split's label strings; the validation and test splits reuse the training encoding.
"""

import json

import h5py
import pandas as pd
import tqdm


def get_data_from_h5(path: str):
    return h5py.File(path, "r")


def load_keypoints_reference(landmarks_ref_path):
    df_keypoints = pd.read_csv(landmarks_ref_path)
    section_keypoints = (df_keypoints["Section"] + "_" + df_keypoints["Key"]).values
    symmetric_index = df_keypoints["SymmetricIndex"] - 1
    return section_keypoints, symmetric_index


def encode_labels(labels):
    unique_labels = sorted(set(labels))
    dict_labels = {label: idx for idx, label in enumerate(unique_labels)}
    inv_dict_labels = {idx: label for label, idx in dict_labels.items()}
    return dict_labels, inv_dict_labels


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def get_dataset_from_hdf5(
    path,
    landmarks_ref,
    dict_labels_dataset=None,
    inv_dict_labels_dataset=None,
    use_filter_frames=False,
    min_frames_possible=6,
):
    print(f"path                  : {path}")
    print(f"landmarks_ref         : {landmarks_ref}")

    section_keypoints, symmetric_index = load_keypoints_reference(landmarks_ref)

    print("Reading dataset metadata...")
    data = get_data_from_h5(path)
    keys = list(data.keys())

    labels_dataset = []
    video_name_dataset = []
    valid_keys = []

    for key in tqdm.tqdm(keys):
        entry = data[key]
        data_video = entry["data"]
        data_label = entry["label"][()].decode("utf-8")
        data_video_name = entry["video_name"][()].decode("utf-8")

        if use_filter_frames and data_video.shape[0] < min_frames_possible:
            continue

        labels_dataset.append(data_label)
        video_name_dataset.append(data_video_name.encode("utf-8"))
        valid_keys.append(key)

    if dict_labels_dataset is None or inv_dict_labels_dataset is None:
        dict_labels_dataset, inv_dict_labels_dataset = encode_labels(labels_dataset)

    encoded_dataset = [dict_labels_dataset[label] for label in labels_dataset]

    return (
        data,  # h5py.File object, read on demand
        valid_keys,
        video_name_dataset,
        labels_dataset,
        encoded_dataset,
        dict_labels_dataset,
        inv_dict_labels_dataset,
        section_keypoints,
        symmetric_index,
    )
