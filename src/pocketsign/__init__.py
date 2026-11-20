"""PocketSign: a lightweight and interpretable pose transformer for isolated sign language recognition.

`import pocketsign` needs numpy only. The models and the training code need torch (`pip install -e
".[train]"`); the inference API is in `inference/pocketsign_inference.py` at the repository root.

    from pocketsign.models import build_model           # torch
    from pocketsign.keypoints import coco133_to_96      # numpy
    from pocketsign.data import prepare_clip            # numpy
"""

__version__ = "1.0.0"

PAPER_TITLE = "PocketSign: A Lightweight and Interpretable Sign Language Recognition for Low-Resource Languages"
