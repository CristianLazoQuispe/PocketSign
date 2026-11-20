import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "inference", ROOT / "scripts" / "eval", ROOT / "scripts" / "unisign"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TOY_CLASSES = ("A", "B", "C", "D", "E", "F")


def write_toy_split(path, n_per_class=2, classes=TOY_CLASSES, seed=0):
    """A tiny HDF5 split in the corpus layout (groups: data [T, 2, 96], label, video_name)."""
    import h5py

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


@pytest.fixture
def toy_corpus(tmp_path):
    """`<tmp>/toy-{Train,Val,Test}.hdf5`: 6 classes x 2 clips each; returns the folder."""
    pytest.importorskip("h5py")
    for split, seed in (("Train", 0), ("Val", 1), ("Test", 2)):
        write_toy_split(tmp_path / f"toy-{split}.hdf5", seed=seed)
    return tmp_path
