"""Prepare a corpus for Uni-Sign's ISLR fine-tuning (Table 3): labels.{train,dev,test} + pose/{train,dev,test}/.

Uni-Sign reads gzip-pickled label dicts `{name: {"name", "gloss", "text", "video_path"}}` and one pose pickle per
clip under `pose/<phase>/<video_path minus .mp4>.pkl`; the class is the `text` field. This writes exactly the
layout the paper's Uni-Sign runs read (they used the Spanish gloss, lower-cased, as `text` for LSP-132 so the 6
signs shared by both sources stay one class).

Input: a CSV with columns split (train/val/test), video (the clip's video_name in the HDF5 files), label,
pose_pkl (path to the clip's RTMPose pickle). Uni-Sign's clip names keep the video name, so
scripts/eval/paired_stats.py can pair its predictions with PocketSign's.
Pose files are symlinked, not copied. Set `POCKETSIGN_UNISIGN_DATA` to `--out-dir` when you run Uni-Sign.

    python scripts/data/make_unisign_inputs.py --clips clips.csv --out-dir '${PS_DATA_ROOT}/unisign/LSP-132'
"""

import argparse
import csv
import gzip
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pocketsign.config import expand_path  # noqa: E402

PHASES = {"train": "train", "val": "dev", "dev": "dev", "test": "test"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", required=True, help="CSV: split,video,label,pose_pkl")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)

    out = expand_path(a.out_dir)
    with open(expand_path(a.clips), newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {"train": {}, "dev": {}, "test": {}}
    for i, r in enumerate(rows):
        phase = PHASES[r["split"].lower()]
        src = expand_path(r["pose_pkl"])
        name = f"{i:05d}"
        video = f"{name}_{os.path.splitext(os.path.basename(r['video']))[0]}.mp4"
        (out / "pose" / phase).mkdir(parents=True, exist_ok=True)
        dst = out / "pose" / phase / f"{video[:-4]}.pkl"
        if not os.path.lexists(dst):
            os.symlink(src.resolve(), dst)
        labels[phase][name] = {"name": name, "gloss": "", "text": r["label"].lower(), "video_path": video}
    for phase, d in labels.items():
        with gzip.open(out / f"labels.{phase}", "wb") as g:
            pickle.dump(d, g)
        print(f"{phase}: {len(d)} clips, {len({x['text'] for x in d.values()})} classes")


if __name__ == "__main__":
    main()
