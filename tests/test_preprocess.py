import numpy as np

from pocketsign.data import prepare_clip


def _clip(T=40, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, (1, 96, 2))
    motion = np.cumsum(rng.normal(0, 0.01, (T, 96, 2)), 0)
    return base + motion


def test_prepare_clip_shapes_and_centring():
    kp = _clip()
    x, mask = prepare_clip(kp, apply_filters=False)
    assert x.shape == (40, 192) and x.dtype == np.float32
    assert mask.shape == (40,) and not mask.any()
    np.testing.assert_allclose(x[0], (kp[0] - 0.5).reshape(-1), rtol=1e-6)


def test_prepare_clip_truncates_at_300():
    x, _ = prepare_clip(_clip(T=350), apply_filters=False)
    assert len(x) == 300


def test_filters_drop_frames_without_hands():
    kp = _clip(T=30)
    kp[10:20, 11:53] = 0  # both hands missing in 10 frames
    x, _ = prepare_clip(kp)
    assert len(x) <= 20


def test_rejects_wrong_layout():
    import pytest

    with pytest.raises(ValueError):
        prepare_clip(np.zeros((5, 133, 2)))
