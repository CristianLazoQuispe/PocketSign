"""Training-side code on a tiny synthetic HDF5 corpus (no GPU, no real data)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")
pytest.importorskip("pandas")
pytest.importorskip("cv2")
pytest.importorskip("sklearn")


def _write_split(path, n_per_class=2, classes=("A", "B", "C", "D", "E", "F"), seed=0):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        i = 0
        for c in classes:
            for _ in range(n_per_class):
                T = int(rng.integers(20, 40))
                base = rng.uniform(0.3, 0.7, (1, 2, 96))
                data = base + np.cumsum(rng.normal(0, 0.01, (T, 2, 96)), 0)
                g = f.create_group(str(i))
                g.create_dataset("data", data=data)
                g.create_dataset("label", data=np.bytes_(c.encode()))
                g.create_dataset("video_name", data=np.bytes_(f"clip{i}.npy".encode()))
                i += 1


def test_args_defaults_are_the_papers():
    from pocketsign.training.args import get_default_args

    a = get_default_args().parse_args([])
    assert (a.hidden_dim, a.num_heads, a.num_layers_1, a.dim_feedforward_encoder) == (192, 4, 3, 64)
    assert a.use_wandb == 0 and a.draw_points == 0
    assert a.gate_mode == "mlp"


def test_metric_moving_average():
    from pocketsign.training.utils import MetricCustom

    m = MetricCustom(window_size=80)
    vals = [m.update(float(i)) for i in range(100)]
    assert vals[0] == 0 and abs(vals[-1] - np.mean(range(20, 100))) < 1e-9


def test_dataset_loader_and_one_epoch(tmp_path):
    from pocketsign.data.loader import DataFactory
    from pocketsign.models import build_model_from_args
    from pocketsign.training import builders
    from pocketsign.training.args import get_default_args
    from pocketsign.training.evaluate import evaluate
    from pocketsign.training.train_loop import train_epoch
    from pocketsign.training.utils import set_seed

    for s, seed in (("Train", 0), ("Val", 1), ("Test", 2)):
        _write_split(tmp_path / f"toy-{s}.hdf5", seed=seed)
    a = get_default_args().parse_args([
        f"--training_set_path={tmp_path}/toy-Train.hdf5", f"--validation_set_path={tmp_path}/toy-Val.hdf5",
        f"--testing_set_path={tmp_path}/toy-Test.hdf5", "--num_classes=6", "--batch_size=4", "--num_workers=0",
        "--epochs=2", "--is_right_dominant=1", "--train_augmentation=1", "--use_mixup=1",
    ])
    g = set_seed(a)
    device = torch.device("cpu")
    model, a = build_model_from_args(a)
    train_set, train_loader, val_set, val_loader, test_set, test_loader, w = DataFactory(
        a, device=device, generator=g).load_all()
    assert len(train_set) == 12 and len(w) == 6
    x, mask, y = next(iter(val_loader))[:3]
    assert x.shape[0] == mask.shape[0] == len(y) and x.shape[-1] == 192
    opt = builders.get_optimizer(model, a)
    crit = builders.get_loss(device, w, a)
    out = train_epoch(model, train_loader, crit, opt, device, clip_grad_max_norm=a.clip_grad_max_norm, epoch=1,
                      args=a, grad_scaler=torch.cuda.amp.GradScaler(enabled=False))
    assert 0 <= out[0] <= 1
    acc, loss, top5 = evaluate([model], test_loader, crit, device, args=a, prefix="test")[:3]
    assert 0 <= acc <= top5 <= 1 and np.isfinite(loss)
