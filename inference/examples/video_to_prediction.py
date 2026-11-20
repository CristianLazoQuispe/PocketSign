"""Example: video file -> RTMPose whole-body keypoints (rtmlib) -> PocketSign prediction.

    pip install rtmlib onnxruntime opencv-python
    python inference/examples/video_to_prediction.py my_sign.mp4 --corpus LSP-132

rtmlib's `Wholebody` returns, per frame, keypoints [n_people, 133, 2] in pixels and scores [n_people, 133]. The
first detected person is kept; frames without a person are left as zeros (the frame filters drop them).
The paper's corpora were extracted with RTMPose-l whole-body (`mode="performance"`); lighter modes run faster
but may lower accuracy.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pocketsign_inference import PocketSignPredictor  # noqa: E402


def extract(video, mode="performance", device="cpu"):
    import cv2
    from rtmlib import Wholebody

    pose = Wholebody(mode=mode, backend="onnxruntime", device=device, to_openpose=False)
    cap = cv2.VideoCapture(str(video))
    kps, scs = [], []
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k, s = pose(frame)
        if len(k):
            kps.append(np.asarray(k[0], np.float32)[:133])
            scs.append(np.asarray(s[0], np.float32)[:133])
        else:
            kps.append(np.zeros((133, 2), np.float32))
            scs.append(np.zeros(133, np.float32))
    cap.release()
    return np.stack(kps), np.stack(scs), width, height


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--corpus", default="LSP-132")
    p.add_argument("--mode", default="performance", choices=["performance", "balanced", "lightweight"])
    a = p.parse_args()
    keypoints, scores, w, h = extract(a.video, a.mode)
    out = PocketSignPredictor.from_hub(a.corpus).predict(keypoints, scores=scores, width=w, height=h)
    for gloss, prob in out["top_k"]:
        print(f"{prob:6.3f}  {gloss}")
    print("gate:", ", ".join(f"{k} {v:.3f}" for k, v in out["gate_regions"].items()))


if __name__ == "__main__":
    main()
