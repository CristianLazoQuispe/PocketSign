# Installation

Python 3.9 or newer. The paper's runs used Python 3.9, PyTorch 2.2.1 with CUDA 12.1, h5py 3.11.0 and numpy 1.26.4,
one NVIDIA A100 per run; Uni-Sign ran in its own environment (its repository's `requirements.txt`).

```bash
git clone https://github.com/CristianLazoQuispe/PocketSign
cd PocketSign
python -m venv .venv && source .venv/bin/activate

pip install -e .                 # numpy + pyyaml: keypoint mapping, clip preprocessing
pip install -e ".[hf]"           # + torch, huggingface_hub: inference from the released weights
pip install -e ".[train]"        # + h5py, pandas, scikit-learn, OpenCV, statsmodels...: training and evaluation
pip install -e ".[onnx,dev]"     # ONNX export / check, pytest and ruff
```

For a specific CUDA build of PyTorch, install it first from https://pytorch.org (for example
`pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121`), then the extras.

## Paths

Copy `.env.example` to `.env` and set:

- `PS_DATA_ROOT`: where the keypoint files live (layout in [data.md](data.md)); default `<repo>/data`.
- `PS_OUTPUT_ROOT`: where checkpoints, logs and evaluation files are written; default `<repo>/outputs`.

Values in the configs and on the command line can be written as `${PS_DATA_ROOT}/...` (quote them in the shell).

## Check

```bash
pytest                          # no GPU and no data needed; torch-dependent tests are skipped without torch
python scripts/eval/count_params.py
```

`count_params.py` prints the parameter counts of Table 2 / Table 5 (PocketSign: 615,076 with 100 classes, of
which 74,112 belong to the keypoint gate; 608,128 with 64 classes and 621,252 with 132).
