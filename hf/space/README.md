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
  - CristianLazoQuispe/PocketSign-demo-models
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
| Models (paper) | https://huggingface.co/CristianLazoQuispe/PocketSign-models |
| Skeletons for "Signs to imitate" | https://huggingface.co/CristianLazoQuispe/PocketSign-demo-models |
| Dataset (LSP-132) | https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose |
| Pose | https://github.com/CristianLazoQuispe/WholebodyPoseEstimation (v2.0.0) |

## What it does

1. Takes a video of one sign (upload or webcam) and a model, which fixes the vocabulary.
2. Runs YOLOX + RTMW whole-body estimation with WholeBodyPose (ONNX Runtime, CPU) on the first detected
   person and keeps PocketSign's 96 keypoints (12 body, 21 per hand, 42 face), divided by the frame size.
3. Applies the evaluation preprocessing (frame filters, centring) to get the `[T, 192]` input.
4. Returns the **top-5 signs** and the **keypoint gate** (one weight in [0, 1] per input coordinate),
   drawn on the clip's mean skeleton and averaged per region (body, non-dominant hand, dominant hand, face).
5. *Signs to imitate*: an animated skeleton of each sign, drawn from our keypoints of one training clip,
   with a dictionary search link for ASL signs.

## Models

| Model | Weights | Test top-1 |
| --- | --- | --- |
| WLASL100 (paper, default) | `PocketSign-models/WLASL100/pocketsign/v2_wlasl100_bucket_s380` | 79.46 |
| MSASL100 (paper) | `PocketSign-models/MSASL100/pocketsign/v2_msasl100_bucket` | 77.94 |
| LSA64 (paper) | `PocketSign-models/LSA64/pocketsign/fo_lsa64_pocket_s382` | 99.69 |
| LSP-132 (paper) | `PocketSign-models/LSP-132/pocketsign/fo_p132_pocket_s381` | 81.28 |
| ASL Citizen 100 (not in the paper) | `PocketSign-demo-models/ASLCitizen100/pocketsign` | 74.65 |
| ASL Citizen 100, PocketSign-L (not in the paper) | `PocketSign-demo-models/ASLCitizen100/pocketsign_l` | 88.78 |

Paper models: Table 2. ASL Citizen 100 models: demo only. PocketSign-L is the same model with more layers
(6 encoder layers instead of 3, feed-forward width 1,024; 3.4M parameters), more accurate.
Every `model.pth` is checked against `MANIFEST.csv` (sha256).

## Pose modes

- `lightweight` (default): RTMPose-lite (YOLOX-tiny + RTMW-m 256), threshold 0.35, the setting of the
  WholeBodyPose Space; fastest on CPU.
- `performance`: the extractor of WLASL100, MSASL100 and LSA64 (WholeBodyPose `icmv2025`: RTMW-l 384,
  RGB frames, threshold 2.5, limb-chain filter); slower. Reads at most 150 frames.
- `balanced`: in between (threshold 0.35).
- LSP-132 always uses its training extractor (Uni-Sign's pipeline: `lightweight`, BGR frames, hand points
  below 0.44 removed).

WholeBodyPose models read about 10 frames per second (every 3rd frame of a 30 fps video). Clips are
capped at 240 frames.

## Files

- `app.py`: the Gradio app.
- `pose96.py`: video to 96 keypoints (both extraction pipelines) and the preprocessing.
- `pocketsign_model.py`: inference copy of the PocketSign model, plus `forward_with_gate`.
- `labels/<corpus>.json`: glosses of the paper models in column order.
- `points_96.csv`, `connections_96.csv`: the 96-point layout and the skeleton edges.
- `examples/`: optional example clips, see `examples/README.md`.

## Run locally

```bash
pip install -r requirements.txt gradio==5.50.0
wholebodypose download rtmw_x_384 yolox_m
HF_TOKEN=<read token> python app.py
```

`PS_CKPT_DIR` / `PS_DEMO_CKPT_DIR` point to local copies of the two model repos instead of the Hub.

## Privacy and disclaimer

Uploaded videos are processed in memory and not stored. This is a research demo, not an interpreter:
expect errors outside the recording conditions of each corpus (one signer, upper body and both hands in
view) and for signs outside the chosen vocabulary.

## Licence

Demo code: Apache-2.0. PocketSign weights and skeletons: CC BY-NC-SA 4.0 (non-commercial; source dataset terms
also apply). RTMW / YOLOX weights: upstream Apache-2.0, trained on non-commercial data (e.g. COCO-WholeBody).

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
