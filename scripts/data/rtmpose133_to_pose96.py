"""Convert RTMPose whole-body keypoints of one video to the 96-point layout PocketSign reads.

Input: a `.npy` of `[T, 133, 2]` pixel coordinates (plus `--scores` `[T, 133]`), or a Uni-Sign style pose
pickle (`keypoints` / `scores`, already divided by width and height). Output: a `.npy` of `[T, 96, 2]` in [0, 1],
ready for `inference/pocketsign_inference.py` or `pocketsign.data.prepare_clip`.

This is the LSP-132 (Uni-Sign pipeline) conversion: hand points scored below 0.44 are zeroed. For WLASL100,
MSASL100 and LSA64 use `inference/pocketsign_inference.py` (`extract_video` / `pose_to_96`), which applies the
WholeBodyPose filter those corpora were extracted with.

To extract the keypoints from a video, rtmlib's `Wholebody` (RTMPose, 133 COCO-WholeBody points) gives, per
frame, `keypoints [n_people, 133, 2]` and `scores [n_people, 133]`; keep the first person and stack the frames
(see inference/examples/video_to_prediction.py).

    python scripts/data/rtmpose133_to_pose96.py kp.npy --scores scores.npy --width 1280 --height 720 -o clip96.npy
    python scripts/data/rtmpose133_to_pose96.py clip.pkl -o clip96.npy
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pocketsign.keypoints import coco133_to_96, normalize_by_frame  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help=".npy [T,133,2] or a pose .pkl")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--scores", default=None, help=".npy [T,133] RTMPose scores (for a .npy input)")
    p.add_argument("--width", type=float, default=None, help="frame width, to normalise pixel coordinates")
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--hand-threshold", type=float, default=0.44,
                   help="LSP-132 pipeline: hand points below this score -> (0, 0)")
    a = p.parse_args(argv)

    if a.input.endswith(".pkl"):
        with open(a.input, "rb") as f:
            d = pickle.load(f)
        kp = np.stack([np.asarray(x).reshape(-1, 2)[:133] for x in d["keypoints"]])
        sc = np.stack([np.asarray(x).reshape(-1)[:133] for x in d["scores"]])
    else:
        kp = np.load(a.input)
        sc = np.load(a.scores) if a.scores else None
    out = coco133_to_96(kp, sc, a.hand_threshold if sc is not None else None)
    if a.width and a.height:
        out = normalize_by_frame(out, a.width, a.height)
    elif out.max() > 2:
        print("warning: coordinates look like pixels; pass --width/--height", file=sys.stderr)
    np.save(a.output, out.astype(np.float32))
    print(f"{a.output}: {out.shape}")


if __name__ == "__main__":
    main()
