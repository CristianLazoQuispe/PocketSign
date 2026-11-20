"""Build the LSP-132 96-keypoint HDF5 splits from RTMPose whole-body pose pickles (how the paper's files were made).

LSP-132 joins two Peruvian Sign Language sources: the Iconic clips (`s<sign>_p<person>.npy` in the clip lists)
and PUCP-DGI305 clips (`s<sign>_p<id>_dgi.npy`). Each clip's pose is a Uni-Sign style pickle
(`{"keypoints": [T x [133, 2]], "scores": [T x [133]]}`, coordinates already divided by the frame width and
height). Every frame is mapped to the 96-point layout (`pocketsign.keypoints.coco133_to_96`) and each hand point
whose RTMPose score is below `--threshold` (0.44, Section 4.1) is set to (0, 0).

Inputs (none of them is redistributed by this repository; the finished files are on the Hugging Face dataset
CristianLazoQuispe/LSP-132-pose):
  --clips-dir      keypoints_{train,val,test}_combined.h5: the clip list, label and split of every clip
  --iconic-pose    folder searched recursively for s<sign>_<GLOSS>_p<person>.pkl
  --dgi-pose       folder searched recursively for <gloss>_<n>_<id>.pkl
Output: <out-dir>/combined132-96-{Train,Val,Test}.hdf5, groups `<i>` with data [T, 2, 96] (float64), label,
video_name: the layout every corpus uses.

    python scripts/data/build_lsp132_pose96.py --clips-dir <dir> --iconic-pose <dir> --dgi-pose <dir> \
        --out-dir '${PS_DATA_ROOT}/pose96/LSP-132'
"""

import argparse
import glob
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pocketsign.config import expand_path  # noqa: E402
from pocketsign.keypoints import coco133_to_96  # noqa: E402

SPLITS = (("train", "Train"), ("val", "Val"), ("test", "Test"))


def load_pose_pickle(path):
    """`[T, 133, 2]` keypoints and `[T, 133]` scores of a Uni-Sign / RTMPose pose pickle."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    kp = np.stack([np.asarray(x).reshape(-1, 2)[:133] for x in d["keypoints"]]).astype(np.float32)
    sc = np.stack([np.asarray(x).reshape(-1)[:133] for x in d["scores"]]).astype(np.float32)
    return kp, sc


def index_pose_files(iconic_dir, dgi_dir):
    iconic, dgi = {}, {}
    for p in glob.glob(os.path.join(iconic_dir, "**", "*.pkl"), recursive=True):
        m = re.match(r"s(\d+)_(.+)_p(\d+)\.pkl$", os.path.basename(p))
        if m:
            iconic[(int(m.group(1)), int(m.group(3)))] = p
    for p in glob.glob(os.path.join(dgi_dir, "**", "*.pkl"), recursive=True):
        m = re.match(r"(.+)_\d+_(\d+)\.pkl$", os.path.basename(p))
        if m:
            dgi[int(m.group(2))] = p
    return iconic, dgi


def pose_file_for(video_name, iconic, dgi):
    if video_name.endswith("_dgi.npy"):
        return dgi[int(re.match(r"s\d+_p(\d+)", video_name).group(1))]
    m = re.match(r"s(\d+)_p(\d+)", video_name)
    return iconic[(int(m.group(1)), int(m.group(2)))]


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--iconic-pose", required=True)
    p.add_argument("--dgi-pose", required=True)
    p.add_argument("--out-dir", default="${PS_DATA_ROOT}/pose96/LSP-132")
    p.add_argument("--threshold", type=float, default=0.44, help="hand-point RTMPose score threshold")
    a = p.parse_args(argv)

    import h5py

    out_dir = expand_path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    iconic, dgi = index_pose_files(str(expand_path(a.iconic_pose)), str(expand_path(a.dgi_pose)))
    for split, name in SPLITS:
        src = h5py.File(expand_path(a.clips_dir) / f"keypoints_{split}_combined.h5", "r")
        with h5py.File(out_dir / f"combined132-96-{name}.hdf5", "w") as g:
            n = 0
            for k in src:
                video = _text(src[k]["video_name"][()])
                label = _text(src[k]["label"][()])
                kp, sc = load_pose_pickle(pose_file_for(video, iconic, dgi))
                data = coco133_to_96(kp, sc, a.threshold).transpose(0, 2, 1)  # [T, 2, 96]
                grp = g.create_group(str(n))
                grp.create_dataset("data", data=data.astype(np.float64))
                grp.create_dataset("label", data=np.bytes_(label.encode()))
                grp.create_dataset("video_name", data=np.bytes_(video.encode()))
                n += 1
        print(f"{name}: {n} clips")


if __name__ == "__main__":
    main()
