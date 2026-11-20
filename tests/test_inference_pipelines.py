"""Inference API: per-corpus keypoint extraction (against hf/space/pose96.py) and the graph / legacy baselines.
No rtmlib or network needed: rtmlib is replaced by a fake model returning fixed keypoints."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf" / "space"))

import pocketsign_inference as inf  # noqa: E402
import pose96  # noqa: E402

from pocketsign.models import build_model  # noqa: E402

W, H = 640, 480


def _rtm_output(n_frames, seed=0):
    """Pixel keypoints [T, 133, 2] and scores [T, 133] spanning both thresholds (0.44 and 2.5)."""
    rng = np.random.default_rng(seed)
    kp = rng.uniform(1, 479, (n_frames, 133, 2))
    sc = rng.choice([0.1, 0.4, 0.5, 1.0, 2.0, 3.0, 6.0], (n_frames, 133))
    sc[:, [5, 6, 7, 8, 9, 10, 91, 112]] = 6.0  # keep the hand chains whole in most frames
    sc[0, 7] = 0.3  # one broken right-arm chain: WholeBodyPose drops the whole left hand
    return kp, sc


def _space_reference(kp, sc, pipeline):
    """The per-frame body of pose96.estimate_video, on given rtmlib outputs."""
    frames = []
    for k, s in zip(kp, sc):
        if pipeline == "wholebodypose":
            k = pose96.threshold_wholebody(k, s, pose96.KPT_THR_BY_MODE["performance"])
        else:
            k = k.copy()
            hand_ids = [pose96.COCO_INDEX_96[j] for j in pose96.HAND_POS]
            k[[i for i in hand_ids if s[i] < pose96.UNISIGN_HAND_THR]] = 0
        frames.append(k / np.array([W, H], dtype=np.float64))
    return pose96.coco_to_96(np.stack(frames))


@pytest.mark.parametrize("pipeline", ["wholebodypose", "unisign"])
def test_pose_to_96_matches_space(pipeline):
    kp, sc = _rtm_output(12)
    out = inf.pose_to_96(kp, sc, W, H, pipeline)
    np.testing.assert_array_equal(out, _space_reference(kp, sc, pipeline))


def test_hand_rule_only_for_lsp132():
    kp, sc = _rtm_output(4)
    sc[:] = 6.0
    sc[:, 95] = 0.4  # a left-hand point below 0.44
    sc[:, 0] = 0.4  # the nose below 0.44
    wbp = inf.pose_to_96(kp, sc, W, H, "wholebodypose")
    uni = inf.pose_to_96(kp, sc, W, H, "unisign")
    hand96 = pose96.COCO_INDEX_96.index(95)
    nose96 = pose96.COCO_INDEX_96.index(0)
    assert (uni[:, hand96] == 0).all() and (uni[:, nose96] != 0).all()
    assert (wbp[:, hand96] == 0).all() and (wbp[:, nose96] == 0).all()  # 0.4 < 2.5
    sc[:, 95] = 1.0  # above 0.44, below 2.5
    assert (inf.pose_to_96(kp, sc, W, H, "unisign")[:, hand96] != 0).all()
    assert (inf.pose_to_96(kp, sc, W, H, "wholebodypose")[:, hand96] == 0).all()
    np.testing.assert_allclose(wbp[:, pose96.COCO_INDEX_96.index(pose96.CHEST)],
                               (kp[:, 5] + kp[:, 6]) / 2 / [W, H])
    with pytest.raises(ValueError):
        inf.pose_to_96(kp, sc, W, H, None)


class _FakeWholebody:
    """Stands in for rtmlib.Wholebody: returns fixed outputs and records the colour order it was fed."""

    def __init__(self, kp, sc):
        self.kp, self.sc, self.i, self.frames = kp, sc, 0, []

    def __call__(self, frame):
        self.frames.append(frame.copy())
        k, s = self.kp[self.i], self.sc[self.i]
        self.i += 1
        return k[None], s[None]


@pytest.mark.parametrize("corpus", ["WLASL100", "LSP-132"])
def test_extract_video_uses_corpus_pipeline(tmp_path, corpus):
    cv2 = pytest.importorskip("cv2")
    n = 6
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
    for _ in range(n):
        frame = np.zeros((H, W, 3), np.uint8)
        frame[..., 2] = 255  # red in BGR
        vw.write(frame)
    vw.release()
    kp, sc = _rtm_output(n, seed=1)
    fake = _FakeWholebody(kp, sc)
    points, meta = inf.extract_video(path, corpus, pose_model=fake)
    pipeline = inf.PIPELINES[corpus]
    assert meta["pipeline"] == pipeline and meta["mode"] == inf.POSE_MODES[pipeline]
    np.testing.assert_array_equal(points, _space_reference(kp, sc, pipeline))
    red_channel = 0 if pipeline == "wholebodypose" else 2  # RGB for WholeBodyPose, BGR for Uni-Sign
    assert fake.frames[0][..., red_channel].mean() > 200


def _release(folder, name, corpus="WLASL100", num_classes=4, config=None, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    m = build_model(name, num_classes)
    m.eval()
    torch.save(m.state_dict(), folder / "model.pth")
    cfg = config or {"build_model": {"name": name, "num_classes": num_classes}}
    cfg = {"corpus": corpus, "id2label": {str(i): f"S{i}" for i in range(num_classes)}, **cfg}
    (folder / "config.json").write_text(json.dumps(cfg))
    return m


def _clip(T, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, (1, 96, 2))
    return base + np.cumsum(rng.normal(0, 0.01, (T, 96, 2)), 0)


def test_fit_graph_clip():
    x = np.arange(80 * 2, dtype=np.float32).reshape(80, 2) + 1
    np.testing.assert_array_equal(inf.fit_graph_clip(x), x[15:65])
    short = inf.fit_graph_clip(x[:20])
    assert short.shape == (50, 2) and (short[20:] == 0).all() and (short[:20] == x[:20]).all()


@pytest.mark.parametrize("name", ["gcn_bert", "pose_tgcn"])
@pytest.mark.parametrize("T", [20, 50, 400])
def test_graph_baselines_predict(tmp_path, name, T):
    m = _release(tmp_path / name, name)
    p = inf.PocketSignPredictor.from_dir(tmp_path / name)
    clip = _clip(T)
    out = p.predict(clip, top_k=2, apply_filters=False)
    assert len(out["top_k"]) == 2 and abs(out["probabilities"].sum() - 1) < 1e-5
    # the evaluation input: centred clip, zero-padded or cropped to 50 frames, padding mask on all-zero frames
    x = (clip - 0.5).reshape(T, 192).astype(np.float32)
    x = x[(T - 50) // 2:(T - 50) // 2 + 50] if T >= 50 else np.concatenate([x, np.zeros((50 - T, 192), np.float32)])
    xt = torch.from_numpy(x)[None]
    with torch.no_grad():
        ref = torch.softmax(m(xt, (xt == 0).all(-1)), -1)[0].numpy()
    np.testing.assert_allclose(out["probabilities"], ref, atol=1e-5)


def test_legacy_run_from_dir(tmp_path):
    folder = tmp_path / "legacy_abc"
    arch = {"hidden_dim": 192, "num_heads": 4, "num_layers_1": 3, "num_layers_2": 3,
            "dim_feedforward_encoder": 64, "dim_feedforward_decoder": 64}
    _release(folder, "cls_only_pos", config={"code_model_name": "cls_only_pos", "architecture": arch})
    sd = torch.load(folder / "model.pth", weights_only=True)
    if "positional_encoder.pe" in sd:  # the legacy runs store a 1,000-row positional table
        sd["positional_encoder.pe"] = sd["positional_encoder.pe"][:, :1000].clone()
        torch.save(sd, folder / "model.pth")
    name, kw = inf.model_spec(json.loads((folder / "config.json").read_text()), folder)
    assert name == "cls_only_pos" and kw["legacy_pad_pooling"] == 1 and kw["num_classes"] == 4
    p = inf.PocketSignPredictor.from_dir(folder)
    assert p.predict(_clip(30), top_k=1)["top_k"][0][0].startswith("S")


def test_unsupported_run_is_reported():
    with pytest.raises(ValueError, match="no released weights"):
        inf.model_spec({"corpus": "LSA64", "model": "unisign_csl", "id2label": {"0": "a"}})


def test_predictor_applies_its_corpus_pipeline(tmp_path):
    kp, sc = _rtm_output(30, seed=2)
    for corpus in ("WLASL100", "LSP-132"):
        _release(tmp_path / corpus, "signert", corpus=corpus)
        p = inf.PocketSignPredictor.from_dir(tmp_path / corpus)
        assert p.pipeline == inf.PIPELINES[corpus]
        np.testing.assert_array_equal(p.to_pose96(kp, sc, W, H), _space_reference(kp, sc, p.pipeline))
