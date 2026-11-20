# Third-party code, models and data

The PocketSign code is released under the Apache License 2.0 (see `LICENSE`); the released weights
(Hugging Face model repo, ONNX exports included) and the LSP-132-pose dataset are CC BY-NC 4.0. It builds on the work below. The four
baselines were re-implemented or adapted inside our own training pipeline (marked * in the paper) so that all
models share the same data, augmentation and checkpoint rule; their files keep a header naming the source.

## Code in this repository

| Component | Where | Source | License |
|---|---|---|---|
| SPOTER* | `src/pocketsign/models/spoter.py`, `layers.py` (decoder layer), parts of the training loop and augmentations | Boháček and Hrúz, "Sign Pose-based Transformer for Word-level Sign Language Recognition", WACVW 2022. https://github.com/matyasbohacek/spoter | Apache-2.0 (Copyright 2021-2022 Matyáš Boháček) |
| SiLT* | `src/pocketsign/models/silt.py` | Luna-Jiménez et al., "Interpreting Sign Language Recognition using Transformers and MediaPipe Landmarks", ICMI 2023 | re-implemented in our pipeline on top of SPOTER* (Apache-2.0) |
| GCN-BERT* | `src/pocketsign/models/gcn_bert.py` | Tunga, Nuthalapati and Wachs, "Pose-based Sign Language Recognition using GCN and BERT", WACVW 2021 | re-implemented in our pipeline |
| Pose-TGCN* | `src/pocketsign/models/pose_tgcn.py` | Li et al., "Word-level Deep Sign Language Recognition from Video", WACV 2020. https://github.com/dxli94/WLASL (`code/TGCN`) | adapted from the WLASL repository; check its terms before redistribution (see note) |

Note: we did not find a license file for the WLASL repository's code at the time of release; the authors of
PocketSign do not claim ownership of the TGCN architecture. Please refer to the upstream repository.

## Code not included (used through scripts)

| Component | Use | Source | License |
|---|---|---|---|
| Uni-Sign | Table 3 comparison (`scripts/unisign/`) | Li et al., "Uni-Sign: Toward Unified Sign Language Understanding at Scale", ICLR 2025. https://github.com/ZechengLi19/Uni-Sign, commit `eed438bcb49e30405cd6ccdfcccca330c134e830`, plus `scripts/unisign/unisign_pocketsign.patch` | no license file in the repository at that commit; we distribute only our patch. The released Uni-Sign_CSL weights (https://huggingface.co/ZechengLi19/Uni-Sign) are CC BY-NC 4.0; our three fine-tunes of them are released under CC BY-NC 4.0 with attribution |
| RTMPose / RTMW (MMPose) | whole-body keypoints of every corpus (133 COCO-WholeBody points) | Jiang et al., "RTMPose", 2023. https://github.com/open-mmlab/mmpose | Apache-2.0 (code and released weights). Note: the RTMW / YOLOX-HumanArt weights were trained on non-commercial data (COCO-WholeBody CC BY-NC 4.0, Human-Art, ...), so commercial use of these weights is not guaranteed |
| rtmlib | keypoint extraction in `inference/examples/video_to_prediction.py` | https://github.com/Tau-J/rtmlib | Apache-2.0 |
| PyTorch, NumPy, h5py, pandas, scikit-learn, OpenCV, statsmodels, huggingface_hub, ONNX Runtime | dependencies | PyPI | BSD / Apache-2.0 / MIT (see each package) |

## Data

| Data | Use | Source | Terms |
|---|---|---|---|
| WLASL100 | Tables 2, 4, 5, 6; Section 4.4 | Li et al., WACV 2020, https://github.com/dxli94/WLASL | C-UDA; keypoints not redistributed by this repository |
| MSASL100 | Tables 2, 4 | Joze and Koller, BMVC 2019, https://www.microsoft.com/en-us/research/project/ms-asl/ | MS-ASL terms; keypoints not redistributed by this repository |
| LSA64 | Tables 2, 3, 4, 6 | Ronchetti et al., CACIC 2016, https://facundoq.github.io/datasets/lsa64/ | CC BY-NC-SA 4.0; keypoints not redistributed by this repository; the LSA64-trained weights we release are therefore CC BY-NC-SA 4.0 |
| LSP-132 (Peruvian Sign Language) | Tables 2, 3, 4, 6 | this work, from the Iconic and PUCP-DGI305 corpora | keypoints released as Hugging Face dataset `CristianLazoQuispe/LSP-132-pose` (see its card) |
| ASL-LEX 2.0 | `configs/asllex_wlasl100_handedness.csv` (handedness of 100 WLASL glosses, Section 4.4 / Figures 3-4) | Sehyr et al., "The ASL-LEX 2.0 Project", JDSE 2021. https://asl-lex.org | CC BY-NC 4.0 |
