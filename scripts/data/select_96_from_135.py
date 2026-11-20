"""Make the 96-keypoint splits of WLASL100 / MSASL100 / LSA64 from the public 135-point pose release.

We do not redistribute those corpora. Their RTMPose keypoints are published (by the dataset owners' terms) as
Hugging Face dataset CristianLazoQuispe/pose-action-recognition, `ISLR/<DS>/<name>_135-{Train,Val,Test}.hdf5`
(groups: data [T, 2, 135], label, video_name, width, height). The paper's 96-point files are a bit-exact column
subset of them (`pocketsign.keypoints.POSE135_TO_96`; checked with np.array_equal on every LSA64 clip). This
script writes `<prefix>-{Train,Val,Test}.hdf5` with data [T, 2, 96], label and video_name, in the same group
order, which is what configs/corpora.yaml expects.

    python scripts/data/select_96_from_135.py --corpus LSA64            # reads ${PS_DATA_ROOT}/pose-action-recognition
    python scripts/data/select_96_from_135.py --corpus WLASL100 --download   # fetch the 135-point splits first
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pocketsign.config import corpora, data_root, expand_path  # noqa: E402
from pocketsign.keypoints import pose135_to_96  # noqa: E402

HF_POSE_DATASET = "CristianLazoQuispe/pose-action-recognition"
SPLITS = ("Train", "Val", "Test")


def convert(src_path, dst_path):
    import h5py

    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for k in src:
            g = dst.create_group(k)
            g.create_dataset("data", data=pose135_to_96(src[k]["data"][()]))
            for field in ("label", "video_name"):
                g.create_dataset(field, data=src[k][field][()])
    return len(h5py.File(dst_path, "r").keys())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True, choices=["WLASL100", "MSASL100", "LSA64"])
    p.add_argument("--source-root", default="${PS_DATA_ROOT}/pose-action-recognition",
                   help="local copy of the 135-point release (same folder layout as on the Hub)")
    p.add_argument("--download", action="store_true", help="download the 135-point splits first")
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                   help="which splits to make (default: all three; evaluation only needs Test)")
    a = p.parse_args(argv)

    c = corpora()[a.corpus]
    root = expand_path(a.source_root)
    rel = c["source_135"]
    if a.download:
        from huggingface_hub import hf_hub_download

        for s in a.splits:
            hf_hub_download(HF_POSE_DATASET, f"{rel}-{s}.hdf5", repo_type="dataset", local_dir=str(root))
    c["split_dir"].mkdir(parents=True, exist_ok=True)
    for s in a.splits:
        src = root / f"{rel}-{s}.hdf5"
        dst = c["split_dir"] / f"{c['prefix']}-{s}.hdf5"
        n = convert(src, dst)
        print(f"{dst.relative_to(data_root()) if dst.is_relative_to(data_root()) else dst}: {n} clips")


if __name__ == "__main__":
    main()
