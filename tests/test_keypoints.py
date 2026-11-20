import numpy as np

from pocketsign.keypoints import (
    CHEST,
    COCO133_TO_96,
    POSE135_TO_96,
    coco133_to_96,
    gate_by_region,
    keypoint_names,
    normalize_by_frame,
    pose135_to_96,
    region_features,
    region_keypoints,
)


def test_mapping_has_96_points():
    assert len(COCO133_TO_96) == 96
    assert len(keypoint_names()) == 96
    assert COCO133_TO_96.count(CHEST) == 1


def test_mapping_layout():
    # 11 COCO body points, chest, 21 + 21 hand points, 42 face points
    assert COCO133_TO_96[:11] == list(range(11))
    assert COCO133_TO_96[11:32] == list(range(91, 112))
    assert COCO133_TO_96[32:53] == list(range(112, 133))
    assert COCO133_TO_96[53] == CHEST
    assert all(23 <= i <= 90 for i in COCO133_TO_96[54:])


def test_135_selection_is_the_published_column_map():
    expected = [*range(0, 11), *range(91, 133), 133, *range(72, 91), 65, 66, 68, 70, 67, 69,
                59, 61, 62, 63, 60, 64, *range(45, 50), *range(40, 45), 71]
    assert POSE135_TO_96 == expected
    data = np.random.rand(7, 2, 135)
    assert pose135_to_96(data).shape == (7, 2, 96)
    assert pose135_to_96(data.transpose(0, 2, 1), layout="TK2").shape == (7, 96, 2)


def test_coco133_to_96_values_and_hand_threshold():
    T = 4
    kp = np.random.rand(T, 133, 2).astype(np.float32)
    out = coco133_to_96(kp)
    assert out.shape == (T, 96, 2)
    np.testing.assert_allclose(out[:, 53], (kp[:, 5] + kp[:, 6]) / 2)
    np.testing.assert_allclose(out[:, 11], kp[:, 91])
    scores = np.ones((T, 133), np.float32)
    scores[:, 91:112] = 0.1  # left hand unreliable
    out = coco133_to_96(kp, scores, hand_threshold=0.44)
    assert (out[:, 11:32] == 0).all()
    assert (out[:, 32:53] != 0).any()
    assert (out[:, :11] != 0).any()  # body is never thresholded


def test_normalize_by_frame_keeps_zeros():
    kp = np.array([[[640.0, 360.0], [0.0, 0.0]]])
    out = normalize_by_frame(kp, 1280, 720)
    np.testing.assert_allclose(out[0, 0], [0.5, 0.5])
    assert (out[0, 1] == 0).all()


def test_regions_partition_the_keypoints():
    regions = region_keypoints()
    allidx = np.concatenate(list(regions.values()))
    assert sorted(allidx.tolist()) == list(range(96))
    assert len(regions["left_hand"]) == 22 and len(regions["right_hand"]) == 22  # 21 + wrist
    assert len(regions["face"]) == 42
    feats = region_features()
    assert sum(len(v) for v in feats.values()) == 192
    g = gate_by_region(np.ones(192))
    assert set(g) == {"body", "left_hand", "right_hand", "face"} and all(v == 1 for v in g.values())
