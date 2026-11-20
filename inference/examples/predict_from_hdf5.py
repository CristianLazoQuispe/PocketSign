"""Example: classify clips of a 96-keypoint HDF5 split with the released LSP-132 model.

    python inference/examples/predict_from_hdf5.py '${PS_DATA_ROOT}/pose96/LSP-132/combined132-96-Test.hdf5' --n 5

(The LSP-132 splits are on the Hugging Face dataset CristianLazoQuispe/LSP-132-pose.)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocketsign_inference import PocketSignPredictor  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("--corpus", default="LSP-132")
    p.add_argument("--n", type=int, default=5)
    a = p.parse_args()

    import h5py

    from pocketsign.config import expand_path

    predictor = PocketSignPredictor.from_hub(a.corpus)
    with h5py.File(expand_path(a.split), "r") as f:
        for key in list(f)[: a.n]:
            keypoints = f[key]["data"][()].transpose(0, 2, 1)  # stored [T, 2, 96] -> [T, 96, 2]
            label = f[key]["label"][()].decode()
            out = predictor.predict(keypoints, top_k=3)
            guesses = ", ".join(f"{g} {q:.2f}" for g, q in out["top_k"])
            print(f"{label:>20s} -> {guesses}")


if __name__ == "__main__":
    main()
