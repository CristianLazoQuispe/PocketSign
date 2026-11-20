"""Machine-specific locations, read from the environment or from the repository's `.env`.

Paths never appear hard-coded in the code or the configs. They are two environment variables, read
from the process environment or from `<repo>/.env` (copy `.env.example`):

    PS_DATA_ROOT     the 96-keypoint HDF5 splits of every corpus, raw pose pickles, Uni-Sign inputs
                     (default: <repo>/data)
    PS_OUTPUT_ROOT   checkpoints, logs, prediction CSVs and evaluation JSONs written by the scripts
                     (default: <repo>/outputs)

A config or a command-line path may be written as `${PS_DATA_ROOT}/...`; `expand_path` resolves it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES = Path(__file__).resolve().parent / "resources"
POINTS_96_CSV = RESOURCES / "points_96.csv"
CONNECTIONS_96_CSV = RESOURCES / "connections_96.csv"

ENV_DEFAULTS = {
    "PS_DATA_ROOT": REPO_ROOT / "data",
    "PS_OUTPUT_ROOT": REPO_ROOT / "outputs",
}
_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_ENV_LOADED = False

PathLike = Union[str, Path]


def load_env(path: Optional[PathLike] = None) -> None:
    """Load `<repo>/.env` (or `path`) into `os.environ` without overriding what is already set.

    Uses python-dotenv when installed and a minimal KEY=VALUE parser otherwise, so `import pocketsign`
    keeps needing numpy only.
    """
    global _ENV_LOADED
    if path is None and _ENV_LOADED:
        return
    env_file = Path(path) if path is not None else REPO_ROOT / ".env"
    if path is None:
        _ENV_LOADED = True
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            os.environ.setdefault(key, value.strip().strip("'\""))
    else:
        load_dotenv(env_file, override=False)


def env_root(name: str) -> Path:
    """`PS_DATA_ROOT` or `PS_OUTPUT_ROOT`, from the environment / `.env`, else the default."""
    load_env()
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    if name in ENV_DEFAULTS:
        return ENV_DEFAULTS[name]
    raise KeyError(f"environment variable {name} is not set (see .env.example)")


def data_root() -> Path:
    return env_root("PS_DATA_ROOT")


def output_root() -> Path:
    return env_root("PS_OUTPUT_ROOT")


def expand_vars(text: str) -> str:
    """Replace `${VAR}` / `$VAR` with its value (the two PS roots fall back to their defaults).

    An unknown, unset variable is an error rather than an empty string.
    """
    return _VAR.sub(lambda m: str(env_root(m.group(1) or m.group(2))), text)


def expand_path(value: PathLike) -> Path:
    return Path(expand_vars(str(value))).expanduser()


def load_yaml(path: PathLike) -> Dict[str, Any]:
    """Read a YAML file (pyyaml is imported here only, so `import pocketsign` does not need it)."""
    import yaml

    with open(expand_path(path)) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping, got {type(data).__name__}")
    return data


def corpora(path: PathLike = REPO_ROOT / "configs" / "corpora.yaml") -> Dict[str, Dict[str, Any]]:
    """The four corpora of the paper (configs/corpora.yaml) with `split_dir` expanded."""
    raw = load_yaml(path)["corpora"]
    out = {}
    for name, c in raw.items():
        c = dict(c)
        c["split_dir"] = expand_path(c["split_dir"])
        out[name] = c
    return out


def split_path(corpus: str, split: str, path: PathLike = REPO_ROOT / "configs" / "corpora.yaml") -> Path:
    """`<split_dir>/<prefix>-<Split>.hdf5` for `split` in train/val/test."""
    c = corpora(path)[corpus]
    name = {"train": "Train", "val": "Val", "test": "Test"}[split.lower()]
    return c["split_dir"] / f"{c['prefix']}-{name}.hdf5"
