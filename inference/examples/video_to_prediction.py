"""Example: video file -> RTMW whole-body keypoints (WholeBodyPose) -> PocketSign prediction.

    pip install "wholebodypose @ git+https://github.com/CristianLazoQuispe/WholebodyPoseEstimation.git@v2.0.0"
    python inference/examples/video_to_prediction.py my_sign.mp4 --corpus LSP-132

The keypoints are extracted with the pipeline the corpus was built with (`hf/space/pose96.py`, as in the demo):
WLASL100, MSASL100 and LSA64 use pose mode 'performance' on RGB frames with the WholeBodyPose limb filter and
threshold 2.5; LSP-132 uses mode 'lightweight' on BGR frames with hand points scored below 0.44 set to (0, 0).
The first detected person is kept; frames without a person are all zeros (the frame filters drop them).
`--mode` replaces the corpus's pose mode by a faster one, which only approximates the training keypoints.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocketsign_inference import CORPORA, PocketSignPredictor  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--corpus", default="LSP-132", choices=CORPORA)
    p.add_argument("--model", default="pocketsign", help="model folder of the Hub repository, e.g. gcn_bert")
    p.add_argument("--mode", default=None, choices=["performance", "balanced", "lightweight"],
                   help="pose mode; default: the one the corpus was extracted with")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    predictor = PocketSignPredictor.from_hub(a.corpus, a.model)
    out = predictor.predict_video(a.video, mode=a.mode, device=a.device)
    meta = out["video_meta"]
    print(f"{meta['pipeline']} pipeline, pose mode {meta['mode']}, {meta['n_frames']} frames")
    for gloss, prob in out["top_k"]:
        print(f"{prob:6.3f}  {gloss}")
    if out["gate_regions"]:
        print("gate:", ", ".join(f"{k} {v:.3f}" for k, v in out["gate_regions"].items()))


if __name__ == "__main__":
    main()
