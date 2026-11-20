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

    rec = {"reference": 73.26, "paper": 73.26, "top1": 73.2558, "graph": False, "n_clips": 258}
    assert rp.status(rec) == "exact"
    rec.update(top1=72.87)
    assert rp.status(rec) == "differs by 1 clip"
    rec.update(top1=72.09)
    assert rp.status(rec) == "differs by 3 clips"
    rec = {"reference": 74.42, "paper": 74.42, "top1": 74.03, "graph": True, "crop_min": 73.9, "crop_max": 75.2,
           "n_clips": 258}
    assert rp.status(rec) == "in crop range"
    rec.update(crop_max=74.03)
    assert rp.status(rec) == "differs by 1 clip"


def _row(path, corpus, model, tables, cell, top1):
    return {"path": path, "corpus": corpus, "model": model, "seed": "42", "paper_table": tables,
            "paper_cell": cell, "metric_top1": top1}


MANIFEST = [
    _row("LSP-132/pocketsign/fo_p132_pocket_s381/model.pth", "LSP-132", "pocketsign", "Table 2; Table 3; Table 6",
         "Table 3: LSP-132 PocketSign (both Uni-Sign rows) = 81.28", "81.28"),
    _row("LSP-132/pocketsign/fo_p132_pocket_s381/config.json", "LSP-132", "pocketsign", "Table 2; Table 3; Table 6",
         "Table 3: LSP-132 PocketSign (both Uni-Sign rows) = 81.28", "81.28"),
    _row("LSP-132/unisign_csl/our_criterion_s42/model.pth", "LSP-132", "unisign_csl", "Table 3",
         "Table 3: LSP-132 Uni-Sign_CSL, our criterion = 82.87", "82.87"),
    _row("LSP-132/unisign_csl/our_criterion_s42/config.json", "LSP-132", "unisign_csl", "Table 3",
         "Table 3: LSP-132 Uni-Sign_CSL, our criterion = 82.87", "82.87"),
    _row("LSA64/unisign_csl/our_criterion_2000ep/final_metrics.json", "LSA64", "unisign_csl", "Table 3",
         "Table 3: LSA64 Uni-Sign_CSL, our criterion = 96.25", "96.25"),
]


def test_unisign_rows_not_scored():
    import reproduce_paper as rp

    pths, uni = rp.select_rows(MANIFEST, {"Table 3"})
    assert [r["path"] for r in pths] == ["LSP-132/pocketsign/fo_p132_pocket_s381/model.pth"]
    assert [r["path"].rsplit("/", 1)[0] for r in uni] == ["LSA64/unisign_csl/our_criterion_2000ep",
                                                          "LSP-132/unisign_csl/our_criterion_s42"]
    assert rp.select_rows(MANIFEST, {"Table 2"})[1] == []
    recs = [rp.unisign_record(r) for r in uni]
    assert recs[1]["paper"] == 82.87 and recs[1]["released"] == 82.87 and recs[1]["run"] == "our_criterion_s42"

    rec = {"path": "LSP-132/pocketsign/fo_p132_pocket_s381", "corpus": "LSP-132", "model": "pocketsign",
           "run": "fo_p132_pocket_s381", "tables": ["Table 3"], "paper_cells": {"Table 3": (81.28, None)},
           "paper": 81.28, "reference": 81.28, "top1": 81.28, "top5": 86.91, "graph": False, "status": "exact"}
    report = rp.build_report([rec], {"Table 3"}, {"unisign": recs})
    assert "## Table 3 (top-1)" in report and "| LSP-132 | pocketsign | fo_p132_pocket_s381 | 81.28 | 81.28 | exact |" \
        in report
    assert "| LSP-132 | unisign_csl | our_criterion_s42 | 82.87 | 82.87 |" in report
    assert "scripts/unisign/eval.sh" in report and "Manifest" not in report


def test_table5_needs_onnxruntime(monkeypatch):
    import sys

    import reproduce_paper as rp

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setattr(rp, "read_manifest", lambda *a: pytest.fail("must stop before any download"))
    with pytest.raises(SystemExit, match=r"\[onnx\]"):
        rp.main(["--table", "5", "--output-root", "/nonexistent"])
