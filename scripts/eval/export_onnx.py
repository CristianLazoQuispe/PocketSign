"""Export a trained PocketSign (or baseline) to ONNX, opset 17, and check it against PyTorch.

Default: inputs `x` [1, 300, 192] and `padding_mask` [1, 300] (True on padded frames); same logits as PyTorch.
`--fixed-frames 55 --no-mask`: single input `x` [1, 55, 192], the layout of the released onnx/pocketsign_WLASL100.onnx.
Graph models (GCN-BERT, Pose-TGCN) always take one input `x` [1, 50, 192]. Output: `logits` [1, num_classes].

    python scripts/eval/export_onnx.py --run-dir <run folder> --out outputs/onnx/pocketsign_LSP-132.onnx
    python scripts/eval/export_onnx.py --run-dir <run folder> --fixed-frames 55 --no-mask --out pocketsign_WLASL100.onnx
"""

import argparse
from pathlib import Path

from _common import load_run_model, single_input


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model-name", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--fixed-frames", "--max-frames", dest="frames", type=int, default=300,
                   help="fixed time axis of the transformer export (default 300)")
    p.add_argument("--no-mask", action="store_true", help="transformers: export `x` only, no padding_mask input")
    p.add_argument("--trusted", action="store_true", help="allow unpickling a full training checkpoint")
    a = p.parse_args(argv)

    import numpy as np
    import torch

    from pocketsign.models import GRAPH_MODELS

    model, cfg = load_run_model(a.run_dir, a.model_name, trusted=a.trusted)
    graph = cfg["model_name"] in GRAPH_MODELS
    single = graph or a.no_mask
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if single:
        w, T = single_input(model, graph), (50 if graph else a.frames)
        torch.onnx.export(w, torch.randn(1, T, 192), a.out, input_names=["x"], output_names=["logits"],
                          opset_version=a.opset)
    else:
        w, T = model, a.frames
        dummy = (torch.randn(1, T, 192), torch.zeros(1, T, dtype=torch.bool))
        torch.onnx.export(w, dummy, a.out, input_names=["x", "padding_mask"], output_names=["logits"],
                          opset_version=a.opset)
    if hasattr(model, "keypoint_attention_map"):
        model.keypoint_attention_map = None
    try:
        import onnxruntime as ort
    except ImportError:
        print(f"wrote {a.out} (onnxruntime not installed: not checked)")
        return
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    for t in ([T] if single else sorted({min(t, T) for t in (23, 55, 140, T)})):
        x = torch.randn(1, t, 192)
        with torch.no_grad():
            ref = w(x).numpy() if single else model(x, None).numpy()
        if single:
            feed = {"x": x.numpy()}
        else:
            xp = np.zeros((1, T, 192), np.float32)
            xp[:, :t] = x.numpy()
            mask = np.ones((1, T), bool)
            mask[:, :t] = False
            feed = {"x": xp, "padding_mask": mask}
        got = sess.run(None, feed)[0]
        err = float(np.abs(ref - got).max())
        print(f"T={t}: max |onnx - torch| = {err:.2e}")
        if err > 1e-3:
            raise SystemExit(f"ONNX output differs from PyTorch at T={t}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
