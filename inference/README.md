# Inference

`pocketsign_inference.py` downloads a released model from the Hugging Face Hub
(`CristianLazoQuispe/PocketSign-models`) and classifies one clip of pose keypoints.

```python
from pocketsign_inference import PocketSignPredictor

predictor = PocketSignPredictor.from_hub("LSP-132")   # or WLASL100, MSASL100, LSA64
out = predictor.predict(keypoints)                     # [T, 96, 2] or [T, 133, 2]
print(out["top_k"])                                    # [(gloss, probability), ...]
print(out["gate_regions"])                             # gate weight of body / hands / face
```

Input:

- `[T, 133, 2]`: RTMPose COCO-WholeBody keypoints (rtmlib `Wholebody`). They are mapped to the 96-point
  layout. Pass `scores=[T, 133]` to zero the hand points scored below 0.44, as the LSP-132 files were built.
- `[T, 96, 2]`: already in the 96-point layout (`src/pocketsign/resources/points_96.csv`), for example a
  clip read from the released HDF5 files (stored as `[T, 2, 96]`: transpose first).
- The coordinates must be in [0, 1]. For pixel coordinates, pass `width=` and `height=` of the frame.

The clip then goes through the same evaluation preprocessing as training (three frame filters, centring at 0.5).
Classifying every clip of the LSP-132 test split this way gives the 81.28% top-1 of Table 2.

Command line: `python inference/pocketsign_inference.py clip.npy --corpus LSP-132`.

Examples:

- `examples/predict_from_hdf5.py`: classify clips of a released HDF5 split.
- `examples/video_to_prediction.py`: video → rtmlib keypoints → prediction.

`from_hub` reads `MANIFEST.csv`, picks the run reported in Table 2 for the corpus (or `run=`), downloads
`model.pth` and `config.json` and checks their sha256. `model.pth` is a plain state_dict, loaded with
`weights_only=True`.
