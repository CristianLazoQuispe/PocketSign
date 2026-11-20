"""The full training run and the evaluation script, end to end on a tiny synthetic corpus (CPU is enough)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
pytest.importorskip("pandas")
pytest.importorskip("cv2")
pytest.importorskip("sklearn")


def _args(corpus, *extra):
    from pocketsign.training.args import get_default_args

    return get_default_args().parse_args([
        f"--training_set_path={corpus}/toy-Train.hdf5", f"--validation_set_path={corpus}/toy-Val.hdf5",
        f"--testing_set_path={corpus}/toy-Test.hdf5", "--num_classes=6", "--num_workers=0", "--resume=0",
        "--model_name=signert", "--train_augmentation=1", "--n_spatial_aug=3", "--n_temporal_aug=3",
        "--is_right_dominant=1", *extra,
    ])


def test_save_checkpoints_flag_parses_booleans():
    from pocketsign.training.args import get_default_args

    parse = get_default_args().parse_args
    assert parse([]).save_checkpoints is True
    assert parse(["--save_checkpoints=0"]).save_checkpoints is False
    assert parse(["--save_checkpoints=False"]).save_checkpoints is False
    assert parse(["--save_checkpoints=1"]).save_checkpoints is True


def test_train_epoch_handles_a_last_batch_of_one_clip(toy_corpus):
    from pocketsign.data.loader import DataFactory
    from pocketsign.models import build_model_from_args
    from pocketsign.training import builders
    from pocketsign.training.train_loop import train_epoch
    from pocketsign.training.utils import set_seed

    a = _args(toy_corpus, "--batch_size=11")  # 12 training clips -> batches of 11 and 1
    g = set_seed(a)
    model, a = build_model_from_args(a)
    train_set, train_loader, *_, w = DataFactory(a, device=torch.device("cpu"), generator=g).load_all()
    assert [len(b[2]) for b in train_loader] == [11, 1]
    opt = builders.get_optimizer(model, a)
    out = train_epoch(model, train_loader, builders.get_loss(torch.device("cpu"), w, a), opt, torch.device("cpu"),
                      epoch=1, args=a, grad_scaler=torch.cuda.amp.GradScaler(enabled=False))
    assert sum(s[2] for s in out[3].values()) == 12


def test_train_selects_the_min_moving_average_of_val_loss(toy_corpus, tmp_path):
    from pocketsign.training.trainer import BEST_CHECKPOINT, LAST_CHECKPOINT, MA_WINDOW, train

    out = tmp_path / "out"
    folder = train(_args(toy_corpus, "--epochs=5", "--batch_size=4", "--use_mixup=1", "--seed=7"),
                   results_dir=out)
    best = torch.load(f"{folder}/{BEST_CHECKPOINT}", map_location="cpu", weights_only=False)
    last = torch.load(f"{folder}/{LAST_CHECKPOINT}", map_location="cpu", weights_only=False)
    val_losses = list(last["val_loss_metric"].values)
    assert len(val_losses) == 5 and last["epoch"] == 5
    moving = [np.mean(val_losses[max(0, i + 1 - MA_WINDOW): i + 1]) for i in range(len(val_losses))]
    assert best["epoch"] == int(np.argmin(moving)) + 1
    run = Path(folder)
    assert run.parent.parent.parent == out / "checkpoints"
    metrics = json.loads((run / "final_metrics.json").read_text())
    assert 0 <= metrics["test_loss_Per-Inst Top-1"] <= metrics["test_loss_Per-Inst Top-5"] <= 1
    assert json.loads((run / "config.json").read_text())["seed"] == 7

    # the evaluation script reproduces the run's own test metrics from the training folder
    import evaluate_checkpoint

    r = evaluate_checkpoint.main(["--run-dir", folder, "--split", f"{toy_corpus}/toy-Test.hdf5", "--trusted",
                                  "--device", "cpu", "--batch-size", "64"])
    assert r["checkpoint"] == BEST_CHECKPOINT and r["n_clips"] == 12
    assert abs(r["top1"] - 100 * metrics["test_loss_Per-Inst Top-1"]) < 1e-6


def test_train_requires_a_validation_split(toy_corpus, tmp_path):
    from pocketsign.training.trainer import train

    a = _args(toy_corpus, "--epochs=1")
    a.validation_set_path = ""
    with pytest.raises(ValueError, match="validation_set_path"):
        train(a, results_dir=tmp_path / "out")


def _legacy_release(folder, model_name, num_classes=6):
    """A released `legacy_*` folder: architecture under `architecture`, model in `code_model_name`, the earlier
    code's 1,000-row positional table in the weights."""
    from pocketsign.models import build_model

    torch.manual_seed(0)
    m = build_model(model_name, num_classes)
    sd = m.state_dict()
    sd["positional_encoder.pe"] = sd["positional_encoder.pe"][:, :1000].clone()
    folder.mkdir(parents=True)
    torch.save(sd, folder / "model.pth")
    cfg = {"run": folder.name, "code_model_name": model_name,
           "architecture": {"hidden_dim": 192, "num_heads": 4, "num_layers_1": 3, "num_layers_2": 3,
                            "dim_feedforward_encoder": 64, "dim_feedforward_decoder": 64},
           "id2label": {str(i): c for i, c in enumerate("ABCDEF"[:num_classes])}}
    (folder / "config.json").write_text(json.dumps(cfg))
    return m


def test_run_config_of_the_three_layouts(tmp_path):
    from _common import load_run_model, run_config

    _legacy_release(tmp_path / "legacy_0000abcd", "encoder_only_pos")
    cfg = run_config(tmp_path / "legacy_0000abcd")
    assert cfg["model_name"] == "encoder_only_pos" and cfg["num_classes"] == 6
    assert cfg["legacy_pad_pooling"] == 1 and cfg["dim_feedforward_encoder"] == 64
    model, _ = load_run_model(tmp_path / "legacy_0000abcd")
    assert type(model).__name__ == "EncoderOnlyPos" and model.mask_padding is False

    train_dir = tmp_path / "1234abcd-192-4-3-3-128-64"
    train_dir.mkdir()
    (train_dir / "config.json").write_text(json.dumps({"model_name": "cls_only_pos", "num_classes": 6}))
    cfg = run_config(train_dir)
    assert cfg["dim_feedforward_encoder"] == 128 and cfg["legacy_pad_pooling"] == 0


def test_evaluate_checkpoint_on_a_legacy_release(toy_corpus, tmp_path):
    import evaluate_checkpoint

    run = tmp_path / "rel" / "legacy_0000abcd"
    _legacy_release(run, "encoder_only_pos_attmap")
    preds = tmp_path / "preds.csv"
    r = evaluate_checkpoint.main(["--run-dir", str(run), "--split", f"{toy_corpus}/toy-Test.hdf5",
                                  "--device", "cpu", "--predictions", str(preds)])
    assert r["model_name"] == "encoder_only_pos_attmap" and r["legacy_pad_pooling"] == 1 and r["n_clips"] == 12
    assert len(preds.read_text().splitlines()) == 13
    r0 = evaluate_checkpoint.main(["--run-dir", str(run), "--split", f"{toy_corpus}/toy-Test.hdf5",
                                   "--device", "cpu", "--legacy-pad-pooling", "0"])
    assert r0["legacy_pad_pooling"] == 0
