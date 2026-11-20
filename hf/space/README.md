---
# Create this Space with private=True; it stays private until the review decision.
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
models:
  - CristianLazoQuispe/PocketSign-models
datasets:
  - CristianLazoQuispe/LSP-132-pose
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

## What it does

1. A video of one sign (upload or webcam) goes through RTMPose whole-body estimation with
   [rtmlib](https://github.com/Tau-J/rtmlib) (onnxruntime, CPU). The first detected person is used.
2. The 133 COCO-WholeBody keypoints are cut to PocketSign's 96 (12 body, 21 per hand, 42 face) and
   divided by the frame size, following the extraction each model was trained on:
   - **LSP-132**: Uni-Sign's extraction (`lightweight` mode; hand points scoring below 0.44 are
     removed), exactly as the paper built LSP-132.
   - **WLASL100, LSA64**: the WholeBodyPose extraction (`performance` mode, threshold 2.5, limb-chain
     filtering). On the free CPU the demo defaults to `lightweight` with a recalibrated threshold
     (0.4; `balanced` 0.5), so predictions can differ from the paper's. `performance` is offered and
     capped at 120 frames.
3. The evaluation loader's frame filters (hands 0.25, missing points 0.75, motion 0.0005) and
   centring give the `[T, 192]` input. Clips are capped at 240 frames.
4. The PocketSign model trained on the chosen corpus returns the **top-5 signs** and its **keypoint
   gate**: one weight in [0, 1] per input coordinate, computed from this clip's mean pose, that scales
   the input before the encoder. The demo draws it on the clip's mean skeleton and averages it per
   region (body, non-dominant hand, dominant hand, face). In the paper, the non-dominant-hand weight
   alone separates one-handed from two-handed ASL signs with an AUC of 0.91.

## Checkpoints

At the first request for a corpus, `app.py` downloads `<corpus>/pocketsign/<run>/model.pth` from
`CristianLazoQuispe/PocketSign-models`. The exact path comes from the repo's `MANIFEST.csv` (row with
that corpus, model `pocketsign` and paper table 2; the highest `metric_top1` if several), unless it is
pinned in the `CHECKPOINTS` constant at the top of `app.py`. The startup log prints the resolved path.
While the models repo is private, the Space needs an `HF_TOKEN` secret with read access. For local
runs, set `PS_CKPT_DIR` to a local copy of the models repo.

## Files

- `app.py`: the Gradio app.
- `pose96.py`: video to 96 keypoints (both extraction pipelines) and the loader preprocessing.
- `pocketsign_model.py`: inference copy of `src/pocketsign/models/pocketsign.py` (parameter names
  unchanged, `strict=True` loading), plus `forward_with_gate`.
- `labels/<corpus>.json`: the glosses in model column order (sorted training glosses).
- `points_96.csv`, `connections_96.csv`: the 96-point layout and the skeleton edges.
- `examples/`: empty on purpose, see `examples/README.md`.

## Run locally

```bash
pip install -r requirements.txt gradio==5.50.0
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
