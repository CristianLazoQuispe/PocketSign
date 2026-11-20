<div align="center">

# PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages

**Viviana Selenia Hanampa Castillo**<sup>1,*</sup> · **Cristian Lazo Quispe**<sup>2,*</sup> · **Mauricio Salazar-Espinosa**<sup>3</sup> · **Harvy Martinez**<sup>3</sup> · **Gissella&nbsp;Bejarano**<sup>4</sup>

<sup>1</sup>Columbia University, USA · <sup>2</sup>Universidad Nacional de Ingeniería, Peru · <sup>3</sup>Pontificia Universidad Católica del Perú, Peru · <sup>4</sup>Marist University, USA<br><sup>*</sup>Equal contribution

*VISAPP 2027 (under review)*

<!-- TODO(camera-ready): point the Paper badge at the published PDF / DOI. -->
[![Paper](https://img.shields.io/badge/Paper-under%20review-lightgrey.svg)](https://cristianlazoquispe.github.io/PocketSign/)
[![Project page](https://img.shields.io/badge/Project-page-2a78d6.svg)](https://cristianlazoquispe.github.io/PocketSign/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-PocketSign--models-ffcc4d.svg)](https://huggingface.co/CristianLazoQuispe/PocketSign-models)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-LSP--132--pose-ffcc4d.svg)](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-ffcc4d.svg)](https://huggingface.co/spaces/CristianLazoQuispe/PocketSign)
[![License: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-green.svg)](LICENSE)
[![Weights and data: CC BY-NC-SA 4.0](https://img.shields.io/badge/Weights%20%26%20data-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<img src="docs/assets/accuracy_vs_size.svg" alt="Top-1 accuracy against parameter count (log scale) on WLASL100 and LSP-132. On LSP-132, PocketSign (0.61M parameters) is within 1.6 points of the pretrained Uni-Sign_CSL (587.75M); on WLASL100, Uni-Sign_ASL, pretrained on ASL, is 12.8 points ahead. The reproduced baselines lie below PocketSign." width="900">

</div>

## TL;DR

Most sign languages have no large corpus to pretrain on. **PocketSign** is a **0.61M-parameter** pose
transformer trained from scratch on the target language alone.

- On **Peruvian (LSP-132)** and **Argentinian (LSA64)** Sign Language it is comparable to Uni-Sign, a
  **956× larger** model pretrained on 1,985 hours of Chinese Sign Language: on LSP-132, 81.28 vs 82.87 top-1
  under our checkpoint rule (not significant, p = 0.13) and vs 81.49 under Uni-Sign's own protocol; on LSA64,
  99.69 vs 96.25.
- It recognises a sign in **about 1–4 ms on a CPU or in a web browser** (2.46 MB model).
- A per-clip **keypoint gate** weights each of its 96 input keypoints, so every prediction can be drawn
  back onto the body; on ASL it separates one- from two-handed signs (AUC 0.91).

## Key results

Per-instance top-1 (%) on the test splits. `*` reproduced in our pipeline with the same 96 keypoints.

| Model | Params | WLASL100 | MSASL100 | LSP-132 | LSA64 |
|---|---:|---:|---:|---:|---:|
| SPOTER* | 1.07M | 70.54 | 68.56 | 77.02 | 96.88 |
| SiLT* | 1.07M | 72.09 | 68.96 | 74.89 | 99.38 |
| GCN-BERT* | 1.88M | 74.42 | 66.45 | 71.49 | 97.81 |
| Pose-TGCN* | 3.60M | 78.29 | 68.96 | 80.32 | 99.38 |
| **PocketSign** | **0.61M** | **79.46** | **77.94** | **81.28** | **99.69** |

LSA64 GCN-BERT*: best of three seeds, from a run trained with horizontal flip and length grouping (the other
baseline cells: no flip, no length grouping; see `configs/paper_runs.yaml`).

Uni-Sign comparison (Table 3), latency (Table 5), the gate ablation (Table 4), seed means (Table 6) and
the interpretability analysis (Section 4.4) are in [docs/reproduce.md](docs/reproduce.md); every
checkpoint behind them is listed in the models repo's `MANIFEST.csv`.

## Quick start

**No install:** open the [demo](https://huggingface.co/spaces/CristianLazoQuispe/PocketSign), upload a
sign video and see the top-5 signs and the gate on the skeleton.

**From the repository** (Python ≥ 3.9):

```bash
git clone https://github.com/CristianLazoQuispe/PocketSign.git && cd PocketSign
pip install -e '.[train,hf,onnx,dev]'
cp .env.example .env                                         # set PS_DATA_ROOT and PS_OUTPUT_ROOT
pytest -q                                                    # no GPU needed
python scripts/download_checkpoints.py --table 2 --model pocketsign   # the four Table 2 models
```

```python
from pocketsign_inference import PocketSignPredictor   # run from inference/
predictor = PocketSignPredictor.from_hub("LSP-132")    # sha256-checked download
result = predictor.predict(keypoints)                  # [T, 96, 2] or [T, 133, 2], in [0, 1]
result = predictor.predict_video("clip.mp4")            # same keypoint extraction as the training corpus
result["top_k"], result["gate_regions"]
```

## Reproducing the paper

`python scripts/eval/reproduce_paper.py --table all` downloads the released weights and test splits and prints
the paper's numbers next to the reproduced ones.

Step-by-step commands for every table are in [docs/reproduce.md](docs/reproduce.md).

```text
docs/
├── installation.md            environments, GPU / CPU
├── reproduce.md               every table and figure of the paper, from the HF downloads
├── data.md                    corpora, splits, 135 → 96 keypoints
├── reproduction_report.md     paper vs reproduced numbers, from the released weights
└── LICENSING.md               licences of code, data and weights
```

## Data

| Corpus | Language | Signs | Train / Val / Test | Pose files |
|---|---|---:|---|---|
| WLASL100 | ASL | 100 | 1,442 / 338 / 258 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| MSASL100 | ASL | 100 | 3,774 / 1,190 / 757 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| LSA64 | Argentinian | 64 | 2,560 / 320 / 320 | [pose-action-recognition](https://huggingface.co/datasets/CristianLazoQuispe/pose-action-recognition) |
| **LSP-132** | **Peruvian** | 132 | 4,048 / 939 / 940 | [**LSP-132-pose**](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose) (released with this work) |

LSP-132 combines a studio recording of 100 signs by 50 consenting signers (signer-independent split)
with 931 clips of 38 signs from PUCP-305 and Aprendo en Casa. The ASL and LSA64 pose files come from
[WholeBodyPose](https://cristianlazoquispe.github.io/WholebodyPoseEstimation); the original videos are
not redistributed. Details in [docs/data.md](docs/data.md).

## Licence

The code is [Apache 2.0](LICENSE). The released weights (including the ONNX exports and the Uni-Sign_CSL
fine-tunes) and the LSP-132-pose dataset are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Details: [docs/LICENSING.md](docs/LICENSING.md); third-party code and data: [THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

<!-- TODO(camera-ready): confirm pages and DOI. -->

```bibtex
@inproceedings{hanampa2027pocketsign,
  title     = {{PocketSign}: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and Salazar-Espinosa, Mauricio and Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Under review}
}
```

<details>
<summary>The ASL and LSA64 pose files come from WholeBodyPose; please also cite it.</summary>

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

</details>

## Acknowledgements

We thank the signers who recorded the Peruvian studio corpus, the creators of PUCP-305, Aprendo en Casa,
WLASL, MS-ASL, LSA64 and ASL-LEX 2.0, the authors of [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign)
for releasing their code and weights, and the authors of [RTMPose](https://github.com/open-mmlab/mmpose)
and [rtmlib](https://github.com/Tau-J/rtmlib).
