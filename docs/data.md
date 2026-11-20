# Data

Every model reads the same input: per clip, `T` frames of 96 RTMPose whole-body keypoints `(x, y)`, divided by
the frame width and height, with keypoints the estimator could not place set to `(0, 0)`. The 96 points and
their order are in `src/pocketsign/resources/points_96.csv`: 11 COCO body points and a chest point (shoulder
midpoint), 21 points per hand, and 42 face points (lips, eyes, eyebrows, nose).

## Layout under `PS_DATA_ROOT`

```
${PS_DATA_ROOT}/
  pose96/                                   what training and evaluation read (configs/corpora.yaml)
    WLASL100/WLASL100_96-{Train,Val,Test}.hdf5
    MSASL100/MSASL100_96-{Train,Val,Test}.hdf5
    LSA64/LSA64_96-{Train,Val,Test}.hdf5
    LSP-132/combined132-96-{Train,Val,Test}.hdf5
  pose-action-recognition/                  optional: 135-point release the first three are made from
    ISLR/WLASL/WLASL100/WLASL100_135-{Train,Val,Test}.hdf5
    ISLR/MSASL/MSASL100/MSASL100_135-...
    ISLR/LSA64/LSA64_135-...
  unisign/<corpus>/                         optional: Uni-Sign inputs (Table 3)
    labels.{train,dev,test}, pose/{train,dev,test}/*.pkl
```

Each HDF5 file holds one group per clip (`"0"`, `"1"`, ...) with:

| dataset | content |
|---|---|
| `data` | float64 `[T, 2, 96]`: frame, (x, y), keypoint |
| `label` | bytes: the gloss |
| `video_name` | bytes: the source clip |

| Corpus | Language | Signs | Train / Val / Test clips |
|---|---|---|---|
| WLASL100 | ASL | 100 | 1,442 / 338 / 258 |
| MSASL100 | ASL | 100 | 3,774 / 1,190 / 757 |
| LSA64 | Argentinian SL | 64 | 2,560 / 320 / 320 (signers 1-8 / 9 / 10) |
| LSP-132 | Peruvian SL | 132 | 4,048 / 939 / 940 |

## Getting the files

**LSP-132.** Download the three splits of the Hugging Face dataset `CristianLazoQuispe/LSP-132-pose` into
`${PS_DATA_ROOT}/pose96/LSP-132/`. They were built from RTMPose pose files of the Iconic and PUCP-DGI305 clips
with `scripts/data/build_lsp132_pose96.py`: COCO-WholeBody 133 → 96 points, hand points scored below 0.44
set to zero.

**WLASL100, MSASL100, LSA64.** We do not redistribute these corpora. Their RTMPose keypoints are published in
the 135-point layout as `CristianLazoQuispe/pose-action-recognition` (subject to each corpus' terms); the 96-point
files are an exact column subset of them:

```bash
python scripts/data/select_96_from_135.py --corpus LSA64 --download
```

(`--download` needs `huggingface_hub`; without it the script reads a local copy under
`${PS_DATA_ROOT}/pose-action-recognition/`.) The result is bit-identical to the files the paper used.

**Your own videos.** Extract RTMPose whole-body keypoints (for example with rtmlib, see
`inference/examples/video_to_prediction.py`) and convert them with `scripts/data/rtmpose133_to_pose96.py`
or `pocketsign.keypoints.coco133_to_96`.

## What the pipeline does with a clip

At training and test time alike (`pocketsign.data.dataset.SignertDataset`, `pocketsign.data.prepare_clip`):

1. frame filters: drop frames with too few visible hand points (0.25), mostly-zero frames (0.75) and frames
   without motion (0.0005);
2. subtract 0.5 from every coordinate;
3. flatten to `[T, 192]`, truncate at 300 frames, pad the batch with zeros and mark the padding.

Training only: Gaussian noise (std 0.001), three spatial and three temporal augmentations (each applied with
probability 0.5), random drop of the non-dominant hand / face region (no horizontal flip:
`--is_right_dominant=1`), and mixup from epoch 10. The graph baselines read a fixed 50-frame crop.
