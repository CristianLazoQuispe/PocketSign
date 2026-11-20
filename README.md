# PocketSign

**PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages**
<br>Viviana Selenia Hanampa Castillo, Cristian Lazo Quispe, Mauricio Salazar-Espinosa, Harvy Martinez,
Gissella Bejarano
<br>VISAPP 2027 (under review)

[![VISAPP 2027](https://img.shields.io/badge/VISAPP-2027-2f6fb0)](https://cristianlazoquispe.github.io/PocketSign/)
[![Project page](https://img.shields.io/badge/Project-page-2f6fb0)](https://cristianlazoquispe.github.io/PocketSign/)
[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](https://cristianlazoquispe.github.io/PocketSign/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-PocketSign--models-yellow)](https://huggingface.co/CristianLazoQuispe/PocketSign-models)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-LSP--132--pose-yellow)](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-yellow)](https://huggingface.co/spaces/CristianLazoQuispe/PocketSign)
[![Deploy project page](https://github.com/CristianLazoQuispe/PocketSign/actions/workflows/pages.yml/badge.svg)](https://github.com/CristianLazoQuispe/PocketSign/actions/workflows/pages.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

**TL;DR** PocketSign is a 0.61M-parameter pose transformer trained from scratch on the target sign
language. On Argentinian (LSA64) and Peruvian (LSP-132) Sign Language it is comparable to Uni-Sign, a
587M-parameter model pretrained on 1,985 hours of Chinese Sign Language, while recognising a sign in
milliseconds on a CPU or in a web browser. A per-clip **keypoint gate** weights each of its 96 input
keypoints, so every prediction can be drawn back onto the body.

> Code, models, dataset and demo are private until the review decision.

## The model

Each frame is 96 RTMPose whole-body keypoints (42 face, 21 per hand, 12 body), divided by the frame
size and flattened to 192 coordinates, which are the transformer's model dimension: there is no input
embedding. The **keypoint gate** computes one weight in [0, 1] per coordinate from the clip's mean pose,
`g = sigmoid(W2 relu(W1 mean_t(x)))`, and multiplies the input by it. Then a fixed sinusoidal positional
encoding, a CLS token, 3 pre-norm encoder layers (4 heads, feed-forward 64, dropout 0.3) and a linear
classifier on the CLS output. 615,076 parameters for 100 signs (608,128 for 64, 621,252 for 132); 2.46 MB in
fp32. The model's code name in the original training code and in run names is `SignERT` / `signert`, and the
gate is `importance_predictor`; [`docs/changes_from_signert.md`](docs/changes_from_signert.md) lists what the
PocketSign work changed in that code.

## Key results

Per-instance top-1 (%) on the test splits. Models trained from scratch (Table 2 of the paper; `*`
reproduced in our pipeline with the same 96 keypoints) and Uni-Sign fine-tuned from its released
Chinese Sign Language weights (Table 3, our checkpoint criterion; the ASL values are its published
results).

| Model | Params | WLASL100 | MSASL100 | LSP-132 | LSA64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPOTER* | 1.07M | 70.54 | 68.56 | 77.02 | 96.88 |
| SiLT* | 1.07M | 72.09 | 68.96 | 74.89 | 99.38 |
| GCN-BERT* | 1.88M | 74.42 | 66.45 | 71.49 | 97.81 |
| Pose-TGCN* | 3.60M | 78.29 | 68.96 | 80.32 | 99.38 |
| **PocketSign** | **0.61M** | **79.46** | **77.94** | **81.28** | **99.69** |
| Uni-Sign (pretrained, 587M) | 587.75M | 92.24 (ASL, published) | 93.26 (ASL, published) | 82.87 (CSL) | 96.25 (CSL) |

On LSP-132, Uni-Sign<sub>CSL</sub> under its authors' original fine-tuning protocol scores 81.49 (gap
0.21 points, McNemar p = 0.92); on LSA64, PocketSign is 3.44 points ahead (p = 0.001).

Latency per sign (ms, one 55-frame clip, batch 1, after model loading; Table 5):

| Model | Server CPU | Laptop CPU | Browser (ONNX Runtime Web) | Server GPU | Laptop GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PocketSign** | **3.62** | **1.25** | **3.40** | **1.04** | **1.12** |
| Uni-Sign<sub>CSL</sub> | 2,735 | 1,210 | 3,180 | 115.45 | 272 |

## Quick start

```bash
git clone https://github.com/CristianLazoQuispe/PocketSign
cd PocketSign
pip install -e .            # the `pocketsign` package (src/pocketsign)
```

Download the released weights (`<corpus>/pocketsign/<run>/{model.pth,final_metrics.json,config.json}`,
`MANIFEST.csv`, and the browser-benchmark export `onnx/pocketsign_WLASL100.onnx` with a fixed
`[1, 55, 192]` input) from
[CristianLazoQuispe/PocketSign-models](https://huggingface.co/CristianLazoQuispe/PocketSign-models):

```bash
python scripts/download_checkpoints.py --table 2 --model pocketsign   # the four Table 2 models
python scripts/download_checkpoints.py --all                          # everything (about 0.38 GB)
python scripts/download_checkpoints.py --help                         # filters: corpus, model, seed, run
```

Recognise a sign from keypoints with the inference API in
[`inference/pocketsign_inference.py`](inference/pocketsign_inference.py): it loads a checkpoint,
takes a `[T, 96, 2]` pose clip (or a video, through RTMPose), applies the paper's preprocessing and
returns the top-k glosses together with the clip's keypoint gate. See the module docstring for the
exact functions and arguments:

```python
from pocketsign_inference import PocketSignPredictor   # run from inference/ (see inference/README.md)
predictor = PocketSignPredictor.from_hub("LSP-132")   # the Table 2 run of that corpus, sha256-checked
result = predictor.predict(keypoints)                  # [T, 96, 2] or [T, 133, 2], coordinates in [0, 1]
result["top_k"], result["gate_regions"]
```

The [demo Space](https://huggingface.co/spaces/CristianLazoQuispe/PocketSign) (code in
[`hf/space/`](hf/space/)) runs the full pipeline on CPU: video, RTMPose whole-body, 96 keypoints,
PocketSign, top-5 signs and the gate drawn on the skeleton.

The [project page](https://cristianlazoquispe.github.io/PocketSign/) is a static site in [`website/`](website/),
deployed by [`.github/workflows/pages.yml`](.github/workflows/pages.yml) after `python scripts/check_website.py`;
[`website/README.md`](website/README.md) describes it and the release-day switch.

## Reproduce the paper

Training, evaluation, the reproduced baselines, Uni-Sign fine-tuning, latency measurement and the
scripts behind every table are documented in [`docs/reproduce.md`](docs/reproduce.md). Machine-specific
paths are two environment variables, `PS_DATA_ROOT` (pose files) and `PS_OUTPUT_ROOT` (checkpoints,
logs, predictions); copy `.env.example` to `.env` to set them.

## Data

| Corpus | Language | Signs | Train / Val / Test | Pose source |
| --- | --- | ---: | --- | --- |
| WLASL100 | ASL | 100 | 1,442 / 338 / 258 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| MSASL100 | ASL | 100 | 3,774 / 1,190 / 757 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| LSA64 | Argentinian | 64 | 2,560 / 320 / 320 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| LSP-132 | Peruvian | 132 | 4,048 / 939 / 940 | [LSP-132-pose](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose) (this work) |

- **LSP-132** is released with this work as 96-keypoint pose (no video), splits and gloss list:
  [CristianLazoQuispe/LSP-132-pose](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose).
  It combines a studio recording of 100 signs by 50 signers (signer-independent split) with 931 clips
  of 38 signs from PUCP-305 and Aprendo en Casa (signer-dependent split). Keypoints come from Uni-Sign's
  own RTMPose extraction, so PocketSign and Uni-Sign<sub>CSL</sub> receive the same input.
- **WLASL100, MSASL100 and LSA64** are not redistributed by this repository. Their RTMPose whole-body
  pose files, produced with the [WholeBodyPose](https://cristianlazoquispe.github.io/WholebodyPoseEstimation)
  framework (Lazo-Quispe et al., ICMV 2025), are published
  in [CristianLazoQuispe/pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition)
  under `ISLR/<DATASET>/<SUBSET>/`; the code selects PocketSign's 96 keypoints from them (see
  [`docs/reproduce.md`](docs/reproduce.md)). The original videos must be obtained from their authors
  under their own terms.

## Citation

```bibtex
@inproceedings{hanampa2027pocketsign,
  title     = {{PocketSign}: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and Salazar-Espinosa, Mauricio and Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  publisher = {SCITEPRESS}
}
```

If you use the WLASL100, MSASL100 or LSA64 pose files, please also cite
[WholeBodyPose](https://cristianlazoquispe.github.io/WholebodyPoseEstimation):

```bibtex
@inproceedings{lazo2026wholebodypose,
  title        = {WholeBodyPose: a unified end-to-end framework for sign language recognition and pose-based training data},
  author       = {Lazo-Quispe, Cristian and Castro-Cruz, Renato and Bejarano, Gissella and Salazar-Espinosa, Mauricio},
  booktitle    = {Eighteenth International Conference on Machine Vision (ICMV 2025)},
  volume       = {14114},
  pages        = {69--79},
  year         = {2026},
  organization = {SPIE}
}
```

## Acknowledgements

We thank the signers who recorded the Peruvian studio corpus, and the creators of PUCP-305, Aprendo en
Casa, WLASL, MS-ASL, LSA64 and ASL-LEX 2.0. We thank the authors of
[Uni-Sign](https://github.com/ZechengLi19/Uni-Sign) for releasing their code and weights, and the
authors of [RTMPose](https://github.com/open-mmlab/mmpose) and [rtmlib](https://github.com/Tau-J/rtmlib).
The baselines follow the published SPOTER, SiLT, GCN-BERT and Pose-TGCN designs; see
[`THIRD_PARTY.md`](THIRD_PARTY.md) for the code and data this repository builds on and their licences.

## License

Code: [Apache License 2.0](LICENSE). The LSP-132 pose dataset and the model weights carry the licences
stated on their Hugging Face cards. Third-party datasets keep their own terms.
