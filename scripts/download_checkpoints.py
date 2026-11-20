"""Download the paper's checkpoints from Hugging Face, verify their sha256 and place them under
``$PS_OUTPUT_ROOT`` (or ``--output-root``), keeping the repo layout::

    $PS_OUTPUT_ROOT/checkpoints/<corpus>/<model>/<run>/{model.pth, final_metrics.json, config.json}
    $PS_OUTPUT_ROOT/checkpoints/onnx/pocketsign_<corpus>.onnx

Selection works on ``MANIFEST.csv`` of ``CristianLazoQuispe/PocketSign-models``; every filter accepts
several values (case-insensitive) and filters combine with AND.

    python scripts/download_checkpoints.py --list                          # everything, no download
    python scripts/download_checkpoints.py --table "Table 2" --model pocketsign
    python scripts/download_checkpoints.py --corpus LSP-132 --model pocketsign --seed 379 380 381
    python scripts/download_checkpoints.py --table "Table 4" --corpus LSA64
    python scripts/download_checkpoints.py --all

``--table`` matches the ``paper_table`` column (``"Table 2"``, ``"Table 3"``, ``"Table 4"``, ``"Table 5"``,
``"Table 6"``, ``"Section 4.2.2"``, ``"Fig3-4, Sec4.4"``; a bare number such as ``2`` also works). By default the
whole run folder (weights, metrics, config) of every matching row is fetched; ``--weights-only`` keeps only
``model.pth`` and ONNX files. ``--all`` and ``--table 3`` include the three Uni-Sign_CSL fine-tunes (about
3.5 GB, 1.2 GB each); ``--table 3 --model pocketsign`` skips them. For a private repo, set ``HF_TOKEN`` (or
``HUGGINGFACE_TOKEN``, also read from ``<repo>/.env``) to a token with read access.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional

REPO_ID = "CristianLazoQuispe/PocketSign-models"
CORPORA = ("WLASL100", "MSASL100", "LSP-132", "LSA64")
CORPUS_ALIASES = {
    "wlasl100": "WLASL100",
    "wlasl": "WLASL100",
    "msasl100": "MSASL100",
    "msasl": "MSASL100",
    "lsp-132": "LSP-132",
    "lsp132": "LSP-132",
    "lsp": "LSP-132",
    "combined132": "LSP-132",
    "pucp-132": "LSP-132",
    "lsa64": "LSA64",
    "lsa": "LSA64",
}
MODEL_ALIASES = {
    "signert": "pocketsign",
    "gcn-bert": "gcn_bert",
    "pose-tgcn": "pose_tgcn",
    "tgcn": "pose_tgcn",
    "uni-sign": "unisign_csl",
    "unisign": "unisign_csl",
}
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if tok:
        return tok
    env = REPO_ROOT / ".env"
    if env.is_file():
        try:
            from dotenv import dotenv_values

            vals = dotenv_values(env)
            return vals.get("HF_TOKEN") or vals.get("HUGGINGFACE_TOKEN")
        except ImportError:
            for ln in env.read_text().splitlines():
                for k in ("HF_TOKEN=", "HUGGINGFACE_TOKEN="):
                    if ln.strip().startswith(k):
                        return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return None  # falls back to a cached `huggingface-cli login`


def _default_output_root() -> Optional[str]:
    """$PS_OUTPUT_ROOT from the environment or <repo>/.env (pocketsign.config), else the plain environment."""
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from pocketsign.config import output_root

        return str(output_root())
    except Exception:
        return os.environ.get("PS_OUTPUT_ROOT")


def _norm(values, aliases, known=None):
    if not values:
        return None
    out = set()
    for v in values:
        key = v.lower()
        val = aliases.get(key, key)
        if known is not None and val not in known:
            raise SystemExit(f"unknown value {v!r}; choose from {sorted(known)}")
        out.add(val)
    return out


def select(rows: List[dict], args) -> List[dict]:
    corpora = _norm(args.corpus, CORPUS_ALIASES, set(CORPORA))
    models = _norm(args.model, MODEL_ALIASES, {r["model"] for r in rows})
    seeds = {str(s) for s in args.seed} if args.seed else None
    tables = []
    for t in args.table or []:
        t = t.strip()
        tables.append(f"table {t}".lower() if t.isdigit() else t.lower())
    runs = {r.lower() for r in args.run} if args.run else None

    def ok(r):
        if corpora and r["corpus"] not in corpora:
            return False
        if models and r["model"] not in models:
            return False
        if seeds and str(r["seed"]) not in seeds:
            return False
        if runs and not any(f"/{x}/" in f"/{r['path'].lower()}" for x in runs):
            return False
        if tables:
            have = [x.strip().lower() for x in r["paper_table"].split(";")]
            if not any(t in have for t in tables):
                return False
        if args.weights_only and not (r["path"].endswith(".pth") or r["path"].endswith(".onnx")):
            return False
        return True

    return [r for r in rows if args.all or ok(r)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--revision", default=None, help="a commit or tag of the models repo (default: main)")
    ap.add_argument(
        "--output-root",
        default=None,
        help="default: $PS_OUTPUT_ROOT (environment or .env), files go to <root>/checkpoints/",
    )
    ap.add_argument(
        "--table", nargs="+", help='"Table 2" ... "Table 6", "Section 4.2.2", or a number (3 includes ~3.5 GB Uni-Sign)'
    )
    ap.add_argument("--corpus", nargs="+", help="WLASL100 MSASL100 LSP-132 LSA64")
    ap.add_argument(
        "--model", nargs="+", help="pocketsign spoter silt gcn_bert pose_tgcn ablation_* control_* unisign_csl"
    )
    ap.add_argument("--seed", nargs="+", type=int)
    ap.add_argument("--run", nargs="+", help="run (experiment) names, e.g. fo_p132_pocket_s381")
    ap.add_argument("--all", action="store_true", help="every file of the manifest (includes ~3.5 GB Uni-Sign weights)")
    ap.add_argument("--weights-only", action="store_true", help="only model.pth / .onnx files")
    ap.add_argument("--list", action="store_true", help="print the selection and exit")
    ap.add_argument("--force", action="store_true", help="re-download files that already verify")
    args = ap.parse_args(argv)
    if not (args.all or args.table or args.corpus or args.model or args.seed or args.run or args.list):
        ap.error("give a filter (--table/--corpus/--model/--seed/--run), --all or --list")

    from huggingface_hub import hf_hub_download

    token = _token()
    manifest = hf_hub_download(args.repo_id, "MANIFEST.csv", revision=args.revision, token=token)
    with open(manifest, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    picked = sorted(select(rows, args), key=lambda r: r["path"])
    if not picked:
        raise SystemExit("nothing matches the filters")
    total = sum(int(r["size"] or 0) for r in picked)
    if args.list:
        for r in picked:
            print(f"{int(r['size'] or 0) / 1e6:8.2f} MB  {r['path']}  [{r['paper_table']}] top-1 {r['metric_top1']}")
        print(f"{len(picked)} files, {total / 1e9:.3f} GB")
        return
    root = args.output_root or _default_output_root()
    if not root:
        ap.error("--output-root or $PS_OUTPUT_ROOT is required")
    root = Path(root).expanduser() / "checkpoints"
    print(f"{len(picked)} files, {total / 1e9:.3f} GB -> {root}")
    failed = []
    for i, r in enumerate(picked, 1):
        dst = root / r["path"]
        if dst.exists() and not args.force and r["sha256"] and _sha256(dst) == r["sha256"]:
            print(f"[{i}/{len(picked)}] ok (present) {r['path']}")
            continue
        src = Path(hf_hub_download(args.repo_id, r["path"], revision=args.revision, token=token))
        if r["sha256"] and _sha256(src) != r["sha256"]:
            failed.append(r["path"])
            print(f"[{i}/{len(picked)}] SHA256 MISMATCH {r['path']}", file=sys.stderr)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        print(f"[{i}/{len(picked)}] ok {r['path']}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed sha256: {failed}")


if __name__ == "__main__":
    main()
