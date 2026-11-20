# Licensing

| Part | Licence | Commercial use | Derivatives | Users must | Why |
|---|---|---|---|---|---|
| Code (this repository, Space app) | [Apache 2.0](../LICENSE) | yes, as is, at your own risk | any licence | keep the copyright and licence notice, mark changes | standard for research code |
| LSP-132-pose keypoints | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | no | same licence | cite PocketSign and the source corpora | the sources are research-only |
| Weights we trained (PocketSign, baselines, ONNX exports) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | no | same licence | cite PocketSign; respect the training-data terms | trained on non-commercial corpora; LSA64 is ShareAlike |
| Uni-Sign_CSL fine-tunes | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | no | same licence | cite Uni-Sign and PocketSign | the upstream weights are CC BY-NC 4.0 |
| Pose-estimation weights (RTMPose / RTMW, YOLOX) | upstream Apache 2.0, not relicensed | not guaranteed | per Apache 2.0 | check the upstream training-data licences | trained on non-commercial data (e.g. COCO-WholeBody) |
| Source corpora (WLASL, MS-ASL, LSA64, PUCP-305, Aprendo en Casa, ASL-LEX) | their own terms | per source | per source | per source | not redistributed here |

The terms of each original dataset also apply to anything derived from it and prevail where they are
stricter. Everything is provided as is, without warranty or liability (Apache 2.0 §7–8, CC §5).
Third-party code and data: [THIRD_PARTY.md](../THIRD_PARTY.md).
