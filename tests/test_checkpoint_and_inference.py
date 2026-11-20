import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pocketsign.checkpoint import adapt_state_dict, load_state_dict  # noqa: E402
from pocketsign.models import build_model  # noqa: E402


def _release(tmp_path, num_classes=5):
    torch.manual_seed(0)
    m = build_model("signert", num_classes)
    torch.save(m.state_dict(), tmp_path / "model.pth")
    cfg = {"build_model": {"name": "signert", "num_classes": num_classes, "hidden_dim": 192, "num_heads": 4,
                           "num_layers_1": 3, "dim_feedforward_encoder": 64, "dropout": 0.3},
           "corpus": "LSP-132", "id2label": {str(i): f"SIGN{i}" for i in range(num_classes)}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return m


def test_plain_and_training_checkpoints(tmp_path):
    m = build_model("signert", 5)
    torch.save(m.state_dict(), tmp_path / "a.pth")
    torch.save({"model_state_dict": m.state_dict(), "epoch": 3}, tmp_path / "b.pth")
    assert load_state_dict(tmp_path / "a.pth").keys() == m.state_dict().keys()
    assert load_state_dict(tmp_path / "b.pth").keys() == m.state_dict().keys()


def test_old_positional_table_is_accepted():
    m = build_model("signert", 5)
    sd = m.state_dict()
    sd["positional_encoder.pe"] = sd["positional_encoder.pe"][:, :1000].clone()
    m.load_state_dict(adapt_state_dict(m, sd))


def test_predictor_from_dir(tmp_path):
    from pocketsign_inference import PocketSignPredictor, select_run

    _release(tmp_path)
    p = PocketSignPredictor.from_dir(tmp_path)
    rng = np.random.default_rng(0)
    kp133 = rng.uniform(100, 600, (30, 133, 2)).astype(np.float32)
    out = p.predict(kp133, scores=np.ones((30, 133)), width=640, height=640, top_k=3)
    assert len(out["top_k"]) == 3 and out["top_k"][0][0].startswith("SIGN")
    assert abs(out["probabilities"].sum() - 1) < 1e-5
    assert set(out["gate_regions"]) == {"body", "left_hand", "right_hand", "face"}
    out96 = p.predict(p.to_pose96(kp133, width=640, height=640))
    assert out96["top_k"][0][0] == p.predict(kp133, width=640, height=640)["top_k"][0][0]

    rows = [{"path": "LSP-132/pocketsign/r1/model.pth", "corpus": "LSP-132", "model": "pocketsign",
             "paper_table": "Table 6"},
            {"path": "LSP-132/pocketsign/r2/model.pth", "corpus": "LSP-132", "model": "pocketsign",
             "paper_table": "Table 2;Table 6"}]
    assert select_run(rows, "LSP-132") == "LSP-132/pocketsign/r2"
    assert select_run(rows, "LSP-132", run="r1") == "LSP-132/pocketsign/r1"
