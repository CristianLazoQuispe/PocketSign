# Inference

`pocketsign_inference.py` downloads a released model from the Hugging Face Hub
(`CristianLazoQuispe/PocketSign-models`) and classifies one clip of pose keypoints.

```python
from pocketsign_inference import PocketSignPredictor

predictor = PocketSignPredictor.from_hub("LSP-132")   # or WLASL100, MSASL100, LSA64
out = predictor.predict_video("sign.mp4")              # pip install -e ".[video]" (WholeBodyPose, ONNX Runtime)
out = predictor.predict(keypoints)                     # [T, 96, 2] in [0, 1], or [T, 133, 2]
print(out["top_k"])                                    # [(gloss, probability), ...]
print(out["gate_regions"])                             # gate weight of body / hands / face
```

Video input is extracted with the pipeline each corpus was built with (`hf/space/pose96.py`, shared with the
demo):

| Corpus | Pipeline | Pose mode | Frames | Thresholding |
|---|---|---|---|---|
| WLASL100, MSASL100, LSA64 | WholeBodyPose | `performance` (YOLOX-m + RTMW-x 384x288) | RGB | limb-chain filter, points below 2.5 set to (0, 0) |
| LSP-132 | Uni-Sign | `lightweight` | BGR | hand points below 0.44 set to (0, 0) |

Both keep the first detected person, divide by frame width / height and put the chest at the shoulder midpoint.

Keypoint input:

- `[T, 133, 2]`: RTMW COCO-WholeBody keypoints (WholeBodyPose `RTMPoseModel`). Pass `scores=[T, 133]` to apply the
  thresholding of the model's corpus (table above); without scores the points are only mapped to the 96-point
  layout. For pixel coordinates, pass `width=` and `height=` of the frame.
- `[T, 96, 2]`: already in the 96-point layout (`src/pocketsign/resources/points_96.csv`) with coordinates in
  [0, 1], for example a clip read from the released HDF5 files (stored as `[T, 2, 96]`: transpose first).

The clip then goes through the same evaluation preprocessing as training (three frame filters, centring at 0.5).
Classifying every clip of the LSP-132 test split this way gives the 81.28% top-1 of Table 2.

Models: `from_hub(corpus, model=...)` loads PocketSign, its ablations and controls, `spoter`, `silt`,
`gcn_bert` and `pose_tgcn`. The graph models read 50 frames: shorter clips are zero-padded, longer ones
centre-cropped (evaluation crops at random). `unisign_csl` has no released weights and is not supported.

Command line: `python inference/pocketsign_inference.py clip.npy --corpus LSP-132`.

Examples:

- `examples/predict_from_hdf5.py`: classify clips of a released HDF5 split.
- `examples/video_to_prediction.py`: video → WholeBodyPose keypoints (corpus pipeline) → prediction.

`from_hub` reads `MANIFEST.csv`, picks the run reported in Table 2 for the corpus (or `run=`), downloads
`model.pth` and `config.json` and checks their sha256. `model.pth` is a plain state_dict, loaded with
`weights_only=True`.
