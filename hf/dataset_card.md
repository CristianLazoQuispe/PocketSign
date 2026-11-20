---
license: cc-by-nc-sa-4.0
pretty_name: "LSP-132-pose: RTMPose keypoints of 132 Peruvian Sign Language signs"
language:
- es
task_categories:
- video-classification
tags:
- sign-language
- peruvian-sign-language
- lsp
- isolated-sign-language-recognition
- pose-estimation
- keypoints
- low-resource
size_categories:
- 1K<n<10K
configs:
- config_name: clips
  default: true
  data_files:
  - split: train
    path: metadata/clips_train.csv
  - split: validation
    path: metadata/clips_val.csv
  - split: test
    path: metadata/clips_test.csv
---

# LSP-132-pose

Whole-body keypoints of **LSP-132**, the Peruvian Sign Language (Lengua de Señas Peruana, LSP) corpus of
**"PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages"**
(VISAPP 2027, under review): 5,927 isolated-sign clips of 132 signs, as 96 RTMPose keypoints per frame.
No video is distributed.

| Resource | Link |
| --- | --- |
| Paper | coming soon |
| Code | https://github.com/CristianLazoQuispe/PocketSign |
| Project page | https://cristianlazoquispe.github.io/PocketSign/ |
| Models | https://huggingface.co/CristianLazoQuispe/PocketSign-models |
| Demo | https://huggingface.co/spaces/CristianLazoQuispe/PocketSign |

> **Status: private, release on acceptance.** The studio recording behind most of this corpus is
> unpublished. All of its signers gave informed consent. It will be released together with the code,
> the weights and the ONNX export of the model once the paper is accepted.
> This dataset is not public yet: its release is pending confirmation from the data owners.
> Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, research use, share alike; see `LICENSE`).

## Composition

LSP-132 combines three sources into 5,927 clips of 132 signs.

| Source | Signs | Clips | Split |
| --- | --- | --- | --- |
| Studio recording (unpublished): 100 signs, each performed once by each of 50 signers (4 clips missing) | 100 | 4,996 | by signer: 34 train / 8 val / 8 test signers (signer-independent) |
| Clips cut from the annotated videos of PUCP-305 (Rodríguez-Mondoñedo et al., 2024) and of the Aprendo en Casa interpretation corpus (Bejarano et al., 2022) | 38 | 931 | stratified 70 / 15 / 15 (signer-dependent: their few signers appear in every split) |

Six of the 38 PUCP-305 / Aprendo en Casa signs are also in the studio recording; their clips are merged
into one class per sign, which gives 132 classes.

| Split | Clips | Studio | PUCP-305 / Aprendo en Casa | Signs |
| --- | --- | --- | --- | --- |
| Train | 4,048 | 3,397 | 651 | 132 |
| Val | 939 | 799 | 140 | 132 |
| Test | 940 | 800 | 140 | 132 |

Training clips per sign range from 8 to 65. Clips have 1 to 683 frames and are not resampled.

## Files

```
combined132-96-Train.hdf5      4,048 clips
combined132-96-Val.hdf5          939 clips
combined132-96-Test.hdf5         940 clips
metadata/labels.json           the 132 glosses in model column order (sorted training glosses)
metadata/clips_{train,val,test}.csv
                               key, video_name, label, label_idx, source, num_frames
layout/points_96.csv           Section (body region), Key (keypoint name), Index, SymmetricIndex (mirror)
layout/connections_96.csv      skeleton edges for drawing
```

Each HDF5 file has one group per clip (`"0"`, `"1"`, ...), each with

| Dataset | Shape / type | Content |
| --- | --- | --- |
| `data` | `[T, 2, 96]` float64 | (x, y) of the 96 keypoints in `points_96.csv` order, divided by the frame width / height; 0 = missing |
| `label` | bytes | the gloss (Spanish, upper case), e.g. `b"LEER"` |
| `video_name` | bytes | `s<sign>_p<signer>.npy` for studio clips, `s<sign>_p<clip>_dgi.npy` for PUCP-305 / Aprendo en Casa clips (anonymous ids) |

```python
import h5py
from huggingface_hub import hf_hub_download

path = hf_hub_download("CristianLazoQuispe/LSP-132-pose", "combined132-96-Test.hdf5", repo_type="dataset")
with h5py.File(path, "r") as f:
    clip = f["0"]
    x = clip["data"][()]                      # (T, 2, 96)
    x = x.transpose(0, 2, 1).reshape(len(x), 192)   # (T, 192): the PocketSign input
    gloss = clip["label"][()].decode()
```

With the code repository, `huggingface-cli download CristianLazoQuispe/LSP-132-pose --repo-type dataset
--local-dir "$PS_DATA_ROOT/pose96/LSP-132"` puts the files where `configs/corpora.yaml` expects them.

## Keypoints

Every clip was processed with Uni-Sign's own RTMPose whole-body extraction pipeline (COCO-WholeBody, 133
points per frame), so that PocketSign and the fine-tuned Uni-Sign_CSL of the paper receive exactly the same
poses. From the 133 points the 96 used by every corpus of the paper are kept: 42 facial landmarks, 21 per
hand and 12 upper-body points (11 body joints plus the shoulder midpoint). Hand keypoints with a detection
score below 0.44 are set to zero. The right hand is treated as dominant.

## Intended use

Research on isolated sign language recognition for low-resource sign languages, as in the paper
(per-instance top-1 on the test split; PocketSign reaches 81.28, Uni-Sign_CSL 82.87 / 81.49).

## Limitations

- 132 isolated signs; not a translation or continuous-signing corpus.
- The test set is small (940 clips): differences of a point or less should be read with care.
- The 931 PUCP-305 / Aprendo en Casa clips are split by clip, not by signer, so their test clips share
  signers with training; only the studio part is signer-independent.

## Licence and data terms

The keypoints, labels, layout files and metadata of this repository are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution, non-commercial (research)
use only. See [`LICENSE`](LICENSE). The dataset is not public yet: its release is pending confirmation
from the data owners. The required attribution is citing the PocketSign paper (below) and, for their part, PUCP-305 and Aprendo en
Casa. **The terms of each original source also apply** and prevail where they are more restrictive. The data
are provided as is, without warranty or liability (CC BY-NC-SA 4.0, section 5). Keypoints were extracted with
RTMPose / RTMW, whose weights were trained on non-commercial data (e.g. COCO-WholeBody).

## Citation

```bibtex
@inproceedings{hanampa2027pocketsign,
  title     = {PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages},
  author    = {Hanampa Castillo, Viviana Selenia and Lazo Quispe, Cristian and Salazar-Espinosa, Mauricio and
               Martinez, Harvy and Bejarano, Gissella},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {Under review}
}

@misc{rodriguez2024pucp305,
  title     = {Lengua de se{\~n}as peruana ({LSP}) - {PUCP} 305 (glosas)},
  author    = {Rodr{\'i}guez-Mondo{\~n}edo, Miguel and P{\'e}rez-Silva, Joe and Velasquez, Henry and Oporto, Sofia and
               Cerna, Fiorella and Ramos, Carlos and Vasquez, Cesar and Bejarano, Gissella},
  year      = {2024},
  publisher = {Portal de Datos Abiertos de la Pontificia Universidad Cat{\'o}lica del Per{\'u}},
  note      = {hdl:20.500.12534/JU4OLG}
}

@inproceedings{bejarano2022perusil,
  title     = {{PeruSIL}: A Framework to Build a Continuous {Peruvian} Sign Language Interpretation Dataset},
  author    = {Bejarano, Gissella and Huamani-Malca, Joe and Cerna-Herrera, Francisco and Alva-Manchego, Fernando and
               Rivas, Pablo},
  booktitle = {Proceedings of the LREC2022 10th Workshop on the Representation and Processing of Sign Languages:
               Multilingual Sign Language Resources},
  pages     = {1--8},
  year      = {2022}
}
```
