"""Load model weights from a released `model.pth` (plain `state_dict`) or a training checkpoint.

A training checkpoint also pickles the moving-average objects, so it can only be read with `trusted=True`
(unpickling runs code from the file). Checkpoints whose pickles reference the module
`Src.signert.training.utils.utils` are mapped onto `pocketsign.training.utils`.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from typing import Any, Dict

_LEGACY_MODULES = ("Src", "Src.signert", "Src.signert.training", "Src.signert.training.utils")
_LEGACY_UTILS = "Src.signert.training.utils.utils"


@contextmanager
def _legacy_module_aliases():
    from .training import utils as ps_utils

    added = []
    for name in _LEGACY_MODULES:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    if _LEGACY_UTILS not in sys.modules:
        sys.modules[_LEGACY_UTILS] = ps_utils
        added.append(_LEGACY_UTILS)
    try:
        yield
    finally:
        for name in added:
            sys.modules.pop(name, None)


def load_state_dict(path, map_location="cpu", trusted: bool = False) -> Dict[str, Any]:
    """Return the model `state_dict` stored in `path` (plain state_dict or training checkpoint)."""
    import torch

    try:
        obj = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        if not trusted:
            raise RuntimeError(
                f"{path} is not a plain weights file; pass trusted=True to unpickle a training checkpoint "
                "you trust"
            ) from None
        with _legacy_module_aliases():
            obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected a state_dict, got {type(obj).__name__}")
    return obj


def adapt_state_dict(model, state: Dict[str, Any], atol: float = 1e-5) -> Dict[str, Any]:
    """Replace a stored fixed sinusoidal table `positional_encoder.pe` of another length (e.g. 1,000 rows) by the
    model's own when their common rows match; any other difference is left for `load_state_dict` to report."""
    key = "positional_encoder.pe"
    own = model.state_dict().get(key)
    old = state.get(key)
    if own is None or old is None or old.shape == own.shape:
        return state
    n = min(old.shape[1], own.shape[1])
    if (old[:, :n].float() - own[:, :n].float()).abs().max() <= atol:
        state = dict(state)
        state[key] = own.clone()
    return state
