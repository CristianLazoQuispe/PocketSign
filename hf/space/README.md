---
# Create this Space with private=True (it stays private until the review decision) and add an HF_TOKEN
# secret with read access to CristianLazoQuispe/PocketSign-models while that repo is private.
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

# PocketSign: top-5 signs and the keypoint gate, live

Demo for *PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource
Languages* (VISAPP 2027, under review).

Viviana Selenia Hanampa Castillo (Columbia University), Cristian Lazo Quispe (Universidad Nacional de
Ingeniería), Mauricio Salazar-Espinosa (Pontificia Universidad Católica del Perú), Harvy Martinez
(Pontificia Universidad Católica del Perú), Gissella Bejarano (Marist College).

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/PocketSign |
| Project page | https://cristianlazoquispe.github.io/PocketSign/ |
| Models | https://huggingface.co/CristianLazoQuispe/PocketSign-models |
| Dataset (LSP-132) | https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose |
| Pose (WLASL100, MSASL100, LSA64) | https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition |

## What it does

1. A video of one sign (upload or webcam) and the corpus whose vocabulary it belongs to (WLASL100,
   MSASL100, LSA64 or LSP-132; dropdown) go through RTMPose whole-body estimation with
   [rtmlib](https://github.com/Tau-J/rtmlib) (onnxruntime, CPU). The first detected person is used.
2. The 133 COCO-WholeBody keypoints are cut to PocketSign's 96 (12 body, 21 per hand, 42 face) and
   divided by the frame size, following the extraction each model was trained on:
   - **LSP-132**: Uni-Sign's extraction (`lightweight` mode; hand points scoring below 0.44 are
     removed), exactly as the paper built LSP-132.
   - **WLASL100, MSASL100, LSA64**: the WholeBodyPose extraction (`performance` mode, threshold 2.5,
     limb-chain filtering). `performance` reproduces the released keypoints (see *Checks* below) but is
     the demo's default. `lightweight` (recalibrated threshold 0.4; `balanced` 0.5) is about twice as fast
     on the free CPU but its predictions can differ slightly from the paper's. `performance` is capped at
     150 frames.
3. The evaluation loader's frame filters (hands 0.25, missing points 0.75, motion 0.0005) and
   centring give the `[T, 192]` input. Clips are capped at 240 frames.
4. The PocketSign model trained on the chosen corpus returns the **top-5 signs** and its **keypoint
   gate**: one weight in [0, 1] per input coordinate, computed from this clip's mean pose, that scales
   the input before the encoder. The demo draws it on the clip's mean skeleton and averages it per
   region (body, non-dominant hand, dominant hand, face). In the paper, the non-dominant-hand weight
   alone separates one-handed from two-handed ASL signs with an AUC of 0.91.

## Checkpoints

Each corpus uses its Table 2 PocketSign model, pinned in the `CHECKPOINTS` constant of `app.py`:

| Corpus | Run in `CristianLazoQuispe/PocketSign-models` | Seed | Table 2 top-1 / top-5 |
| --- | --- | ---: | --- |
| WLASL100 (default) | `WLASL100/pocketsign/v2_wlasl100_bucket_s380` | 380 | 79.46 / 94.96 |
| MSASL100 | `MSASL100/pocketsign/v2_msasl100_bucket` | 379 | 77.94 / 91.02 |
| LSA64 | `LSA64/pocketsign/fo_lsa64_pocket_s382` | 382 | 99.69 / 100.00 |
| LSP-132 | `LSP-132/pocketsign/fo_p132_pocket_s381` | 381 | 81.28 / 86.91 |

At the first request for a corpus, `app.py` downloads `MANIFEST.csv`, the run's `model.pth` (checked
against the manifest's sha256) and `config.json` (its `id2label` must equal `labels/<corpus>.json`). If a
pinned path is missing from the manifest, the manifest's Table 2 row for that corpus is used and the log
says so. The startup log prints the resolved path.

Access: while the models repo is private, add an `HF_TOKEN` secret (read access) to the Space; once the
repo is public, no secret is needed (anonymous download). For local runs, `PS_CKPT_DIR` can point to a
local copy of the models repo instead of the Hub.

## Checks

- With this folder's own `pose96.preprocess` and `pocketsign_model.py`, the four checkpoints above give
  exactly their Table 2 top-1 / top-5 on the released test keypoints (WLASL100, MSASL100, LSA64 from
  `pose-action-recognition` `*_135` files with the 96-point selection; LSP-132 from `LSP-132-pose`).
- `pose96.estimate_video` in `performance` mode, run on raw LSA64 and MSASL100 test videos, reproduces
  the released `*_135` keypoints (detected/undetected mask agreement 0.998-0.9997, mean absolute
  coordinate difference below 1e-4 of the frame size) and the same top-5 as the released keypoints.
  `lightweight` agrees on 0.90-0.99 of the mask and kept the correct top-1 on those clips.
- `tests/test_space.py` in the code repository keeps the keypoint mapping, preprocessing, model copy,
  labels and pinned checkpoints identical to the `pocketsign` package and `configs/paper_runs.yaml`.

## Files

- `app.py`: the Gradio app.
- `pose96.py`: video to 96 keypoints (both extraction pipelines) and the loader preprocessing.
- `pocketsign_model.py`: inference copy of `src/pocketsign/models/pocketsign.py` (parameter names
  unchanged, `strict=True` loading), plus `forward_with_gate`.
- `labels/<corpus>.json`: the glosses in model column order (sorted training glosses), for WLASL100,
  MSASL100, LSA64 and LSP-132.
- `points_96.csv`, `connections_96.csv`: the 96-point layout and the skeleton edges.
- `examples/`: empty on purpose, see `examples/README.md`.

## Run locally

```bash
pip install -r requirements.txt gradio==5.50.0
HF_TOKEN=<read token, only while the models repo is private> python app.py
# or, with a local copy of the models repo:
PS_CKPT_DIR=/path/to/PocketSign-models python app.py
```

## Privacy and disclaimer

Uploaded videos are processed in memory and not stored. No dataset video is distributed with this
Space. This is a research demo, not an interpreter: expect errors outside the recording conditions of
each corpus (one signer, upper body and both hands in view), and for signs outside the chosen
vocabulary.

## Citation

```bibtex
% TODO(camera-ready): the paper is under review; update booktitle, pages and DOI after the decision.
@inproceedings{hanampa2027pocketsign,
  title     = {{PocketSign}: A Lightweight and Interpretable Sign Language Recognition for
               Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and
               Salazar-Espinosa, Mauricio and Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and
               Applications (VISAPP)},
  year      = {2027}
}
```
