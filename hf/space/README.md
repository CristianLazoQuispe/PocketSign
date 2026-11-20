---
title: PocketSign
emoji: 🤟
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Lightweight, interpretable sign recognition (0.61M params)
suggested_hardware: cpu-basic
models:
  - CristianLazoQuispe/PocketSign-models
datasets:
  - CristianLazoQuispe/LSP-132-pose
  - CristianLazoQuispe/pose-action-recognition
tags:
  - sign-language-recognition
  - pose-estimation
  - interpretability
---

# PocketSign: top-5 signs and the keypoint gate

Demo for *PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages* (VISAPP 2027, under review).

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/PocketSign |
| Project page | https://cristianlazoquispe.github.io/PocketSign/ |
| Models | https://huggingface.co/CristianLazoQuispe/PocketSign-models |
| Dataset (LSP-132) | https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose |
| Pose (WLASL100, MSASL100, LSA64) | https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition |

## What it does

1. Takes a video of one sign (upload or webcam) and the corpus whose vocabulary it belongs to (WLASL100,
   MSASL100, LSA64 or LSP-132).
2. Runs RTMPose whole-body estimation with [rtmlib](https://github.com/Tau-J/rtmlib) (onnxruntime, CPU) on
   the first detected person and keeps PocketSign's 96 keypoints (12 body, 21 per hand, 42 face), divided by
   the frame size.
3. Applies the evaluation preprocessing (frame filters, centring) to get the `[T, 192]` input.
4. Returns the **top-5 signs** and the **keypoint gate** (one weight in [0, 1] per input coordinate),
   drawn on the clip's mean skeleton and averaged per region (body, non-dominant hand, dominant hand, face).

### Pose modes

- `performance` (default): the extractor the WLASL100, MSASL100 and LSA64 models were trained on (score
  threshold 2.5, limb-chain filtering). Reads at most 150 frames.
- `balanced`, `lightweight`: faster, with recalibrated thresholds (0.5, 0.4); predictions are approximate.
- LSP-132 always uses its training extractor (Uni-Sign's pipeline, `lightweight` mode, hand points below
  0.44 removed).

Clips are capped at 240 frames.

## Models

Each corpus uses its Table 2 PocketSign model from `CristianLazoQuispe/PocketSign-models` (`CHECKPOINTS` in
`app.py`):

| Corpus | Run | Seed | Table 2 top-1 / top-5 |
| --- | --- | ---: | --- |
| WLASL100 (default) | `WLASL100/pocketsign/v2_wlasl100_bucket_s380` | 380 | 79.46 / 94.96 |
| MSASL100 | `MSASL100/pocketsign/v2_msasl100_bucket` | 379 | 77.94 / 91.02 |
| LSA64 | `LSA64/pocketsign/fo_lsa64_pocket_s382` | 382 | 99.69 / 100.00 |
| LSP-132 | `LSP-132/pocketsign/fo_p132_pocket_s381` | 381 | 81.28 / 86.91 |

`app.py` downloads `MANIFEST.csv`, the run's `model.pth` (sha256-checked) and `config.json` (its `id2label`
must equal `labels/<corpus>.json`). Set an `HF_TOKEN` secret with read access if the models repo is private;
`PS_CKPT_DIR` points to a local copy of the models repo instead of the Hub.

## Files

- `app.py`: the Gradio app.
- `pose96.py`: video to 96 keypoints (both extraction pipelines) and the preprocessing.
- `pocketsign_model.py`: inference copy of the PocketSign model, plus `forward_with_gate`.
- `labels/<corpus>.json`: the glosses in model column order.
- `points_96.csv`, `connections_96.csv`: the 96-point layout and the skeleton edges.
- `examples/`: optional example clips, see `examples/README.md`.

## Run locally

```bash
pip install -r requirements.txt gradio==5.50.0
HF_TOKEN=<read token> python app.py
# or, with a local copy of the models repo:
PS_CKPT_DIR=/path/to/PocketSign-models python app.py
```

## Privacy and disclaimer

Uploaded videos are processed in memory and not stored. This is a research demo, not an interpreter:
expect errors outside the recording conditions of each corpus (one signer, upper body and both hands in
view) and for signs outside the chosen vocabulary.

## Licence

Demo code: Apache-2.0. PocketSign weights: CC BY-NC-SA 4.0 (non-commercial; see the models repo). RTMPose /
RTMW weights (via rtmlib): upstream Apache-2.0, trained on non-commercial data (e.g. COCO-WholeBody).

## Citation

```bibtex
@inproceedings{hanampa2027pocketsign,
  title     = {{PocketSign}: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and Salazar-Espinosa, Mauricio and Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Under review}
}
```

\* Viviana Selenia Hanampa Castillo and Cristian Lazo Quispe contributed equally.
