"""The evaluation entry points read every released config.json layout (current and earlier code version)."""

import json

import pytest

torch = pytest.importorskip("torch")

from pocketsign.models import build_model  # noqa: E402


def _legacy_release(tmp_path, name="encoder_only_pos_attmap", num_classes=5):
    m = build_model(name, num_classes)
    torch.save(m.state_dict(), tmp_path / "model.pth")
    cfg = {"code_model_name": name, "model": "ablation_meanpool_gate",
           "architecture": {"hidden_dim": 192, "num_heads": 4, "num_layers_1": 3, "num_layers_2": 3,
                            "dim_feedforward_encoder": 64, "dim_feedforward_decoder": 64},
           "weights": {"evaluation_note": "padding frames are not masked (legacy_pad_pooling=1)",
                       "num_parameters": sum(p.numel() for p in m.parameters())},
           "paper_cells": [{"table": "Table 4", "cell": "x", "value": "80.23"}],
           "id2label": {str(i): f"SIGN{i}" for i in range(num_classes)}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_read_run_earlier_code_layout(tmp_path):
    from evaluate_checkpoint import read_run

    _legacy_release(tmp_path)
    ckpt, cfg, labels = read_run(tmp_path, None)
    assert ckpt.name == "model.pth"
    assert cfg["model_name"] == "encoder_only_pos_attmap" and cfg["num_heads"] == 4
    assert labels == {f"SIGN{i}": i for i in range(5)}


def test_reproduce_helpers(tmp_path):
    import reproduce_paper as rp

    cfg = _legacy_release(tmp_path)
    assert rp.legacy_padding(cfg) and not rp.legacy_padding({"weights": {}})
    assert rp.model_name(cfg) == "encoder_only_pos_attmap"
    assert rp.count_params(cfg) == cfg["weights"]["num_parameters"]
    assert rp.paper_value(cfg, "Table 4") == (80.23, None)
    t2 = {"paper_cells": [{"table": "Table 2", "value": "79.46 / 94.96"},
                          {"table": "Table 6", "value": "78.94 +- 0.89"}]}
    assert rp.paper_value(t2, "Table 2") == (79.46, 94.96) and rp.paper_value(t2, "Table 6") is None

    rec = {"reference": 72.87, "paper": 73.26, "top1": 73.2558, "graph": False}
    assert rp.status(rec) == "= paper (manifest differs)"
    rec = {"reference": 74.42, "paper": 74.42, "top1": 74.03, "graph": True, "crop_min": 73.9, "crop_max": 75.2}
    assert rp.status(rec) == "in crop range"
    rec.update(crop_max=74.2)
    assert rp.status(rec) == "DIFFERS"
