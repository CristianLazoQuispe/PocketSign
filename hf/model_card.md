---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: video-classification
tags:
- sign-language
- sign-language-recognition
- isolated-sign-language-recognition
- pose-estimation
- keypoints
- transformer
- interpretability
- low-resource
- onnx
datasets:
- CristianLazoQuispe/LSP-132-pose
metrics:
- accuracy
---

# PocketSign: checkpoints

Trained weights for **"PocketSign: A Lightweight and Interpretable Sign Language Recognition for
Low-Resource Languages"** (VISAPP 2027, under review).

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/PocketSign |
| Project page | https://cristianlazoquispe.github.io/PocketSign/ |
| LSP-132 keypoints | https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose |
| Demo | https://huggingface.co/spaces/CristianLazoQuispe/PocketSign |

PocketSign is a 0.61M-parameter pose transformer for isolated sign language recognition. Its input is the
sequence of 96 RTMPose whole-body keypoints of a clip (42 face, 21 per hand, 12 upper body), flattened to
`[T, 192]`. A **keypoint gate** gives one weight in [0, 1] per input coordinate and scales the input before
three pre-norm encoder layers (4 heads, feed-forward 64) with sinusoidal positional encoding and a CLS-token
classifier. Each gate weight belongs to a named keypoint, so every prediction can be drawn back onto the body.

## Results (per-instance test accuracy, %)

Table 2: best run of each model, all trained in the same pipeline (same input, augmentation and checkpoint
rule). `*`: reproduced by the authors.

| Model | WLASL100 top-1 / top-5 | MSASL100 | LSP-132 | LSA64 |
| --- | --- | --- | --- | --- |
| SPOTER* | 70.54 / 89.92 | 68.56 / 86.00 | 77.02 / 84.79 | 96.88 / 99.38 |
| SiLT* | 72.09 / 91.09 | 68.96 / 84.41 | 74.89 / 84.79 | 99.38 / 100.00 |
| GCN-BERT* | 74.42 / 91.47 | 66.45 / 83.88 | 71.49 / 85.11 | 97.81 / 99.38 |
| Pose-TGCN* | 78.29 / 90.70 | 68.96 / 86.00 | 80.32 / 85.64 | 99.38 / 100.00 |
| **PocketSign (0.61M)** | **79.46 / 94.96** | **77.94 / 91.02** | **81.28 / 86.91** | **99.69 / 100.00** |

Table 3: Uni-Sign_CSL (587.75M, pretrained on Chinese Sign Language, fine-tuned per corpus).

| Corpus | Uni-Sign_CSL, our criterion | Uni-Sign_CSL, orig. protocol (20 epochs) | PocketSign |
| --- | --- | --- | --- |
| LSP-132 | 82.87 | 81.49 | 81.28 |
| LSA64 | 96.25 | 96.25 | 99.69 |

Table 6 (mean ± sd over seeds): PocketSign 81.06 ± 0.28 on LSP-132 (3 seeds), 78.94 ± 0.89 on WLASL100
(3 seeds), 98.75 ± 0.77 on LSA64 (4 seeds). All seeds of every Table 6 model are released.

## Released models

| `model` folder | Paper | Corpora |
| --- | --- | --- |
| `pocketsign` | Tables 2, 3, 5, 6; Section 4.4 (`WLASL100/pocketsign/interpretability_029b3184`) | all four |
| `spoter`, `silt`, `gcn_bert`, `pose_tgcn` | Tables 2, 6 | all four |
| `ablation_{meanpool,cls}_{nogate,gate}` | Table 4 (gate ablation) | all four |
| `control_static_gate`, `control_nogate_ffn128` | Section 4.2.2 | WLASL100 |
| `unisign_csl` | Table 3 (LSA64 "our criterion": metrics only, no checkpoint or log) | LSP-132, LSA64 |
| `onnx/pocketsign_WLASL100.onnx` | Table 5 (browser latency), WLASL100 seed 379 (latency does not depend on the weights) | WLASL100 |

Layout:

```
<corpus>/<model>/<run>/model.pth            plain state_dict, loads with torch.load(..., weights_only=True)
<corpus>/<model>/<run>/final_metrics.json   test metrics of the released checkpoint
<corpus>/<model>/<run>/config.json          build_model arguments, num_parameters, recipe, checkpoint epoch,
                                            id2label, paper cells
onnx/pocketsign_WLASL100.onnx               fixed input x [1, 55, 192], output logits [1, 100]
MANIFEST.csv                                one row per file: path, sha256, size, corpus, model, seed,
                                            paper_table, paper_cell, metric_top1, source_path
```

`corpus` is `WLASL100`, `MSASL100`, `LSP-132` or `LSA64`; `run` ends in `_s<seed>` (seed 379 when absent).
`paper_table` / `paper_cell` in `MANIFEST.csv` give the printed number(s) each run backs. Each run releases
the checkpoint with the lowest 80-epoch moving average of validation loss. The LSA64 baselines of seeds 380
and 381 were trained with flip augmentation and length bucketing (`training` in their `config.json`). Parameter names:
`importance_predictor` is the keypoint gate, `linear_class` the classifier.

Input: float tensor `[B, T, 192]`, the 96 keypoints in the order of `points_96.csv` (code repository), each
(x, y) divided by frame width and height, unreliable keypoints set to 0, right hand dominant.

## Usage

Download (with the code repository; files are sha256-checked):

```bash
python scripts/download_checkpoints.py --table "Table 2" --model pocketsign
python scripts/download_checkpoints.py --corpus LSP-132 --model pocketsign --seed 381
python scripts/download_checkpoints.py --list --table "Table 6"
```

Load in Python:

```python
import json, torch
from huggingface_hub import hf_hub_download
from pocketsign.models import build_model   # pip install -e . in the code repository

repo = "CristianLazoQuispe/PocketSign-models"
run = "LSP-132/pocketsign/fo_p132_pocket_s381"
state = torch.load(hf_hub_download(repo, f"{run}/model.pth"), map_location="cpu", weights_only=True)
config = json.load(open(hf_hub_download(repo, f"{run}/config.json")))
model = build_model(**config["build_model"]).eval()
model.load_state_dict(state, strict=True)
```

For `interpretability_029b3184` and the Table 4 WLASL100 / MSASL100 runs, pass `state` through
`pocketsign.checkpoint.adapt_state_dict(model, state)` first (1,000-position encoding table).

Evaluate:

```bash
python scripts/eval/reproduce_paper.py --table 2          # also 3 4 4.2.2 5 6 4.4, or all
python scripts/eval/evaluate_checkpoint.py --run-dir <run folder> --split <Test.hdf5> --out result.json
```

Evaluate the Table 4 WLASL100 / MSASL100 runs with `--legacy-pad-pooling 1 --batch-size 64`
(`reproduce_paper.py` does this).

The Uni-Sign_CSL weights (`{"model": state_dict}`, bfloat16) need Uni-Sign's code at commit `eed438b`
(https://github.com/ZechengLi19/Uni-Sign) with `scripts/unisign/unisign_pocketsign.patch` applied:
`bash scripts/unisign/eval.sh model.pth <out_dir>`.

## Training data

WLASL100, MSASL100 and LSA64 use the official splits and the RTMPose keypoints released with WholeBodyPose
(Lazo-Quispe et al., 2026). LSP-132 (Peruvian Sign Language, 5,927 clips of 132 signs) is released as
keypoints in [LSP-132-pose](https://huggingface.co/datasets/CristianLazoQuispe/LSP-132-pose).

## Intended use and limitations

Research on pose-based isolated sign recognition. Each model recognises only the 64-132 signs of its corpus,
from clips of one isolated sign; it is not a sign-language translator. The LSP-132 and LSA64 test sets are
small (940 and 320 clips), and part of the LSP-132 test set shares signers with training.

## Licence

All weights in this repository (`model.pth`, `onnx/`, `unisign_csl`) are released under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution (cite the paper below and
the training dataset), non-commercial use only, share alike. The terms of each source dataset also apply
(WLASL C-UDA, MS-ASL terms, LSA64 CC BY-NC-SA 4.0; LSP-132 sources: see the LSP-132-pose dataset card).
The `unisign_csl` weights are fine-tuned from Uni-Sign_CSL (Li et al., ICLR 2025,
https://huggingface.co/ZechengLi19/Uni-Sign, CC BY-NC 4.0); please credit Uni-Sign as well. The keypoint
extractors (RTMPose / RTMW, YOLOX) are upstream Apache-2.0 but their weights were trained on non-commercial
data (e.g. COCO-WholeBody). Provided as is, without warranty. The code is Apache-2.0
([GitHub](https://github.com/CristianLazoQuispe/PocketSign)).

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
