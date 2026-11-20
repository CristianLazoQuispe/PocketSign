"""The demo Space (hf/space/) vendors its own copy of the keypoint mapping, the clip preprocessing and the
model; these tests keep the copies identical to the package. No pose model, gradio or network needed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "hf" / "space"
sys.path.insert(0, str(SPACE))

import pose96  # noqa: E402

from pocketsign.config import CONNECTIONS_96_CSV, POINTS_96_CSV  # noqa: E402
from pocketsign.data.preprocess import prepare_clip  # noqa: E402
from pocketsign.keypoints import CHEST, COCO133_TO_96, POSE135_TO_96, region_keypoints  # noqa: E402


def test_layout_files_identical():
    assert (SPACE / "points_96.csv").read_bytes() == Path(POINTS_96_CSV).read_bytes()
    assert (SPACE / "connections_96.csv").read_bytes() == Path(CONNECTIONS_96_CSV).read_bytes()


def test_coco_mapping_matches_package():
    assert [CHEST if i == pose96.CHEST else i for i in pose96.COCO_INDEX_96] == COCO133_TO_96
    # the 135-point release layout: chest is column 133
    assert [133 if i == pose96.CHEST else i for i in pose96.COCO_INDEX_96] == POSE135_TO_96
    regions = region_keypoints()
    assert pose96.LEFT_HAND_96 == list(regions["left_hand"])
    assert pose96.RIGHT_HAND_96 == list(regions["right_hand"])
    assert pose96.FACE_96 == list(regions["face"])
    assert pose96.BODY_96 == list(regions["body"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_preprocess_matches_package(seed):
    rng = np.random.default_rng(seed)
    kp = rng.uniform(0, 1, (60, 96, 2))
    kp[rng.random((60, 96)) < 0.3] = 0  # missing points
    kp[5:9] = kp[4]  # static frames
    kp[20:25, pose96.LEFT_HAND_96 + pose96.RIGHT_HAND_96] = 0  # no hands
    x_space, _ = pose96.preprocess(kp)
    x_pkg, _ = prepare_clip(kp)
    np.testing.assert_array_equal(x_space, x_pkg)


def test_labels_sorted_and_sized():
    corpora = yaml.safe_load((ROOT / "configs" / "corpora.yaml").read_text())["corpora"]
    for corpus, spec in corpora.items():
        lab = json.loads((SPACE / "labels" / f"{corpus}.json").read_text(encoding="utf-8"))
        assert lab["corpus"] == corpus
        assert len(lab["glosses"]) == lab["num_classes"] == spec["num_classes"]
        assert lab["glosses"] == sorted(set(lab["glosses"]))


def test_space_checkpoints_are_table2_runs():
    import app

    runs = yaml.safe_load((ROOT / "configs" / "paper_runs.yaml").read_text())["table2"]
    assert set(app.CHECKPOINTS) == {k for k, v in app.CORPORA.items() if "folder" not in v} == set(runs)
    for corpus, path in app.CHECKPOINTS.items():
        assert path == f"{corpus}/pocketsign/{runs[corpus]['pocketsign']['run']}/model.pth"


def test_model_copy_matches_package():
    torch = pytest.importorskip("torch")
    from pocketsign_model import build_pocketsign

    from pocketsign.models.pocketsign import PocketSign

    torch.manual_seed(0)
    ref = PocketSign(num_classes=100).eval()
    copy = build_pocketsign(100).eval()
    copy.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(1, 37, 192)
    with torch.inference_mode():
        logits, gate = copy.forward_with_gate(x)
        np.testing.assert_allclose(logits.numpy(), ref(x).numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gate.numpy(), ref.gate(x)[:, 0].numpy(), rtol=1e-6, atol=1e-6)
    assert sum(p.numel() for p in copy.parameters()) == 615076
