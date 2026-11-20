import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_args_flags(monkeypatch, tmp_path):
    pytest.importorskip("yaml")
    out = subprocess.run([sys.executable, str(ROOT / "scripts/train/corpus_args.py"), "LSA64"], check=True,
                         capture_output=True, text=True, env={"PS_DATA_ROOT": str(tmp_path), "PATH": ""}).stdout
    assert f"--training_set_path={tmp_path}/pose96/LSA64/LSA64_96-Train.hdf5" in out
    assert "--num_classes=64" in out and "--is_right_dominant=1" in out


def test_train_cli_parses_the_papers_flags():
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    from pocketsign.training.args import get_default_args

    flags = ("--model_name=signert --use_wandb=0 --draw_points=0 --resume=0 --epochs=6000 "
             "--early_stopping_patience=800 --hidden_dim=192 --num_heads=4 --num_layers_1=3 "
             "--dim_feedforward_encoder=64 --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 "
             "--seed=379 --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 "
             "--use_mixup=1 --is_right_dominant=1 --bucket_by_length=1 --gate_mode=mlp --init_from=").split()
    a = get_default_args().parse_args(flags)
    assert a.epochs == 6000 and a.bucket_by_length == 1


def test_train_scripts_dry_run(tmp_path):
    pytest.importorskip("yaml")
    import os

    env = dict(os.environ, DRY_RUN="1", PYTHON=sys.executable, PS_DATA_ROOT=str(tmp_path))
    out = subprocess.run(["bash", str(ROOT / "scripts/train/table2_pocketsign.sh"), "LSP-132"], check=True,
                         capture_output=True, text=True, env=env).stdout
    assert "--model_name=signert" in out and "--seed=381" in out and "--bucket_by_length=1" in out
    assert "--num_classes=132" in out and "--epochs=6000" in out
