"""Export a trained PocketSign (or baseline) to ONNX, opset 17, and check it against PyTorch.

The transformers are exported with a fixed window of `--max-frames` (300, the training truncation) and two
inputs: `x` `[1, 300, 192]` float32 (the prepared clip of `pocketsign.data.prepare_clip`, zero-padded at the end)
and `padding_mask` `[1, 300]` bool (True on padded frames). Because the gate pools only valid frames and the
encoder ignores masked keys, this gives the same logits as PyTorch on the unpadded clip (checked below).
(PyTorch 2.2's tracer bakes the sequence length into nn.MultiheadAttention, so a dynamic time axis does not
export.) Graph models (GCN-BERT, Pose-TGCN) take one input `x` `[1, 50, 192]`. Output: `logits` `[1, num_classes]`.
The released files are named `onnx/pocketsign_<corpus>.onnx` on the Hugging Face model repository.

    python scripts/eval/export_onnx.py --run-dir <run folder> --out outputs/onnx/pocketsign_LSP-132.onnx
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
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--trusted", action="store_true", help="allow unpickling a full training checkpoint")
    a = p.parse_args(argv)

    import numpy as np
    import torch

    from pocketsign.models import GRAPH_MODELS

    model, cfg = load_run_model(a.run_dir, a.model_name, trusted=a.trusted)
    graph = cfg["model_name"] in GRAPH_MODELS
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if graph:
        w, T = single_input(model, graph), 50
        torch.onnx.export(w, torch.randn(1, T, 192), a.out, input_names=["x"], output_names=["logits"],
                          opset_version=a.opset)
    else:
        w, T = model, a.max_frames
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
    for t in ([T] if graph else [23, 55, 140, T]):
        x = torch.randn(1, t, 192)
        with torch.no_grad():
            ref = (w(x) if graph else model(x, None)).numpy()
        if graph:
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
