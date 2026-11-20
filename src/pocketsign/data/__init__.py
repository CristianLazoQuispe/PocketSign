"""Data pipeline: HDF5 splits, frame filters, augmentations, batching, single-clip preprocessing.

`prepare_clip` needs numpy only. The dataset / loader classes need torch, h5py, pandas and opencv
(install the `train` extra) and are imported from their modules:

    from pocketsign.data.dataset import SignertDataset
    from pocketsign.data.loader import DataFactory
"""

from .preprocess import filter_clip, prepare_clip

__all__ = ["filter_clip", "prepare_clip"]
