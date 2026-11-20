"""Stage, upload and verify the LSP-132 keypoint dataset (HF dataset repo, always private).

``--build`` makes a staging tree of SYMLINKS to the three HDF5 splits (no copy) and writes the small
generated files next to them::

    combined132-96-{Train,Val,Test}.hdf5     symlinks to --source (groups: data [T, 2, 96], label, video_name)
    metadata/labels.json                     the 132 glosses in model column order (sorted training glosses)
    metadata/clips_{train,val,test}.csv      key, video_name, label, label_idx, source, num_frames
    layout/points_96.csv, layout/connections_96.csv   copied from src/pocketsign/resources
    README.md                                hf/dataset_card.md
    LICENSE                                  hf/dataset_LICENSE.md

``--upload`` creates the repo private (refuses to write to a public one) and pushes the tree with
``upload_large_folder``; ``--cards-only`` uploads README.md and LICENSE alone; ``--verify`` checks the sha256
and size of every remote file against the staging tree. The token comes from ``$HF_TOKEN`` /
``$HUGGINGFACE_TOKEN`` or ``HUGGINGFACE_TOKEN`` in ``--env-file``; it is never printed.

    python hf/upload_dataset.py --build --source "$PS_DATA_ROOT/pose96/LSP-132" --staging hf_staging/lsp132
    python hf/upload_dataset.py --dry-run --staging hf_staging/lsp132
    python hf/upload_dataset.py --upload --staging hf_staging/lsp132
    python hf/upload_dataset.py --verify --staging hf_staging/lsp132
    python hf/upload_dataset.py --cards-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
RESOURCES = HERE.parent / "src" / "pocketsign" / "resources"
REPO_ID = "CristianLazoQuispe/LSP-132-pose"
PREFIX = "combined132-96"
SPLITS = (("Train", "train"), ("Val", "val"), ("Test", "test"))
EXPECTED = {"Train": 4048, "Val": 939, "Test": 940}
MAX_BYTES = 15e9
_LEAK = re.compile(r"(/home/|/data/|/mnt/|/scratch/|/Users/)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _token(env_file: Optional[str]) -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not tok and env_file and Path(env_file).is_file():
        from dotenv import dotenv_values

        vals = dotenv_values(env_file)
        tok = vals.get("HUGGINGFACE_TOKEN") or vals.get("HF_TOKEN")
    if not tok:
        raise SystemExit("no HF_TOKEN / HUGGINGFACE_TOKEN in the environment or --env-file")
    return tok


def _check_card(card: Path) -> None:
    from huggingface_hub import DatasetCard

    data = DatasetCard(card.read_text(encoding="utf-8")).data.to_dict()
    if data.get("license") != "other" or data.get("license_link") != "LICENSE":
        raise SystemExit(f"{card}: YAML must say license: other / license_link: LICENSE")


def _source(video_name: str) -> str:
    return "pucp305_aprendo_en_casa" if video_name.endswith("_dgi.npy") else "studio"


def build(a) -> Dict:
    import h5py

    src, staging = Path(a.source), Path(a.staging)
    files = {sp: src / f"{PREFIX}-{sp}.hdf5" for sp, _ in SPLITS}
    missing = [str(p.name) for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing in --source: {missing}")
    total = sum(p.stat().st_size for p in files.values())
    if total > MAX_BYTES:
        raise SystemExit(f"{total / 1e9:.2f} GB > 15 GB: stop and ask before uploading")
    if a.clean and staging.exists():
        shutil.rmtree(staging)
    (staging / "metadata").mkdir(parents=True, exist_ok=True)
    (staging / "layout").mkdir(parents=True, exist_ok=True)
    rows: Dict[str, List[dict]] = {}
    train_labels = set()
    for sp, low in SPLITS:
        out = []
        with h5py.File(files[sp], "r") as f:
            for k in sorted(f.keys(), key=int):
                g = f[k]
                v = g["video_name"][()].decode()
                lab = g["label"][()].decode()
                out.append({"key": k, "video_name": v, "label": lab, "source": _source(v),
                            "num_frames": int(g["data"].shape[0])})
                if g["data"].shape[1:] != (2, 96):
                    raise SystemExit(f"{sp}/{k}: data shape {g['data'].shape}, expected (T, 2, 96)")
        if len(out) != EXPECTED[sp]:
            raise SystemExit(f"{sp}: {len(out)} clips, expected {EXPECTED[sp]}")
        rows[low] = out
        if sp == "Train":
            train_labels = {r["label"] for r in out}
    glosses = sorted(train_labels)
    idx = {g: i for i, g in enumerate(glosses)}
    for low, out in rows.items():
        extra = {r["label"] for r in out} - train_labels
        if extra:
            raise SystemExit(f"{low}: labels not in train: {sorted(extra)}")
        with open(staging / "metadata" / f"clips_{low}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["key", "video_name", "label", "label_idx", "source", "num_frames"])
            w.writeheader()
            for r in out:
                w.writerow(dict(r, label_idx=idx[r["label"]]))
    (staging / "metadata" / "labels.json").write_text(
        json.dumps({"corpus": "LSP-132", "num_classes": len(glosses), "glosses": glosses}, ensure_ascii=False,
                   indent=1) + "\n", encoding="utf-8")
    for name in ("points_96.csv", "connections_96.csv"):
        if not (RESOURCES / name).is_file():
            raise SystemExit(f"missing {RESOURCES / name}")
        shutil.copyfile(RESOURCES / name, staging / "layout" / name)
    for sp, p in files.items():
        dst = staging / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.abspath(p), dst)
    shutil.copyfile(Path(a.card), staging / "README.md")
    shutil.copyfile(Path(a.license), staging / "LICENSE")
    for p in staging.rglob("*"):
        if p.is_file() and p.suffix in (".csv", ".json", ".md", "") and p.stat().st_size < 5e6:
            if _LEAK.search(p.read_text(encoding="utf-8")):
                raise SystemExit(f"leak check failed in {p.relative_to(staging)}")
    by_source: Dict[str, int] = {}
    for out in rows.values():
        for r in out:
            by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    return {"clips": {k: len(v) for k, v in rows.items()}, "by_source": by_source, "classes": len(glosses),
            "hdf5_gb": round(total / 1e9, 3), "staging": str(staging)}


def _listing(staging: Path) -> List[Tuple[Path, str]]:
    return sorted((p, p.relative_to(staging).as_posix()) for p in staging.rglob("*")
                  if p.is_file() and not p.relative_to(staging).as_posix().startswith(".cache"))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.environ.get("PS_LSP132_DIR"),
                    help=f"dir with {PREFIX}-{{Train,Val,Test}}.hdf5; $PS_LSP132_DIR")
    ap.add_argument("--staging", default=os.environ.get("PS_HF_DATASET_STAGING"), help="$PS_HF_DATASET_STAGING")
    ap.add_argument("--card", default=str(HERE / "dataset_card.md"))
    ap.add_argument("--license", default=str(HERE / "dataset_LICENSE.md"))
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--env-file", default=os.environ.get("PS_ENV_FILE", ".env"),
                    help="file with HUGGINGFACE_TOKEN= (used only if the environment has no token)")
    ap.add_argument("--build", action="store_true", help="build the staging tree (symlinks + metadata)")
    ap.add_argument("--clean", action="store_true", help="with --build: remove the staging dir first")
    ap.add_argument("--upload", action="store_true", help="upload the staging tree (private repo)")
    ap.add_argument("--cards-only", action="store_true", help="upload README.md and LICENSE only")
    ap.add_argument("--verify", action="store_true", help="sha256 + size of every remote file vs the staging tree")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded; no network")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    for p in (Path(a.card), Path(a.license)):
        if not p.is_file():
            raise SystemExit(f"missing {p}")
    _check_card(Path(a.card))
    if a.build:
        if not (a.source and a.staging):
            ap.error("--build needs --source and --staging")
        print(json.dumps(build(a), indent=1))

    if a.cards_only:
        files = [(Path(a.card), "README.md"), (Path(a.license), "LICENSE")]
    elif a.upload or a.dry_run or a.verify:
        if not a.staging:
            ap.error("--staging is required")
        files = _listing(Path(a.staging))
    else:
        return
    if a.dry_run or a.upload or a.cards_only:
        total = 0
        for src, dst in files:
            total += src.stat().st_size
            print(f"{src.stat().st_size:>12}  {dst}")
        print(f"{len(files)} files, {total / 1e9:.3f} GB -> {a.repo_id} (dataset, private)")
        if total > MAX_BYTES:
            raise SystemExit("more than 15 GB: stop and ask")
    if a.dry_run:
        print("dry run: nothing uploaded")
        return

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=_token(a.env_file))
    if a.upload or a.cards_only:
        api.create_repo(a.repo_id, repo_type="dataset", private=True, exist_ok=True)
        if not api.dataset_info(a.repo_id).private:
            raise SystemExit(f"{a.repo_id} exists and is PUBLIC; refusing to upload")
        if a.cards_only:
            ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in files]
            info = api.create_commit(a.repo_id, repo_type="dataset", operations=ops,
                                     commit_message="LSP-132-pose: dataset card and licence")
            print("committed", info.oid)
        else:
            api.upload_large_folder(repo_id=a.repo_id, repo_type="dataset", folder_path=a.staging,
                                    private=True, ignore_patterns=[".cache/**"], num_workers=a.workers,
                                    print_report_every=120)
        print("private:", api.dataset_info(a.repo_id).private)

    if a.verify:
        info = api.dataset_info(a.repo_id, files_metadata=True)
        remote = {}
        for s in info.siblings:
            lfs = getattr(s, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            if sha is None and isinstance(lfs, dict):
                sha = lfs.get("sha256")
            remote[s.rfilename] = (s.size, sha)
        local = dict((dst, src) for src, dst in files)
        missing = sorted(set(local) - set(remote))
        unexpected = sorted(set(remote) - set(local) - {".gitattributes"})
        mismatch = []
        with tempfile.TemporaryDirectory() as tmp:
            for dst, src in sorted(local.items()):
                if dst not in remote:
                    continue
                size, sha = remote[dst]
                if sha is None:
                    sha = sha256(Path(hf_hub_download(a.repo_id, dst, repo_type="dataset", token=api.token,
                                                      local_dir=tmp)))
                if sha != sha256(src) or (size is not None and size != src.stat().st_size):
                    mismatch.append(dst)
        ok = bool(info.private) and not (missing or unexpected or mismatch)
        print(json.dumps({"repo": a.repo_id, "sha": info.sha, "private": info.private, "remote_files": len(remote),
                          "missing": missing, "unexpected": unexpected, "mismatch": mismatch, "ok": ok}, indent=1))
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    sys.exit(main())
