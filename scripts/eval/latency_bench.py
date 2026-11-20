"""Table 5: per-sign inference time of the pose models.

Protocol (as in the paper): one clip (batch 1) of 55 frames (50 for the graph models GCN-BERT and Pose-TGCN, their
fixed clip length), 30 warm-up runs then 300 timed runs, median (5th / 95th percentiles too); CPU on one thread;
GPU with CUDA synchronisation when available. The architectures are built with the paper's hyper-parameters and a
100-sign head; trained weights do not change the time, but `--run-dir name=<folder>` loads them when given.
Uni-Sign's time in Table 5 was measured with its own inference code and is not reproduced here.

    python scripts/eval/latency_bench.py --out outputs/latency.json
"""

import argparse
import json
import platform
import time

from _common import load_run_model, single_input

MODELS = (  # paper label, model name
    ("Encoder only", "cls_only_pos"),
    ("PocketSign", "signert"),
    ("GCN-BERT", "gcn_bert"),
    ("SiLT", "silt"),
    ("SPOTER", "spoter"),
    ("Pose-TGCN", "pose_tgcn"),
)


def timed(model, x, cuda, warm, runs):
    import numpy as np
    import torch

    with torch.no_grad():
        for _ in range(warm):
            model(x)
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return {"p50": float(np.median(ts)), "p05": float(np.percentile(ts, 5)), "p95": float(np.percentile(ts, 95))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq-len", type=int, default=55)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--models", nargs="*", default=None, help="subset of model names")
    p.add_argument("--run-dir", action="append", default=[], help="name=<run folder> to load trained weights")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--trusted", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    import torch

    from pocketsign.models import GRAPH_MODELS, build_model

    runs = dict(x.split("=", 1) for x in a.run_dir)
    gpu = torch.cuda.is_available() and not a.no_gpu
    out = {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if gpu else None, "seq_len": a.seq_len, "seq_len_graph_models": 50,
           "warmup": a.warmup, "runs": a.runs, "batch": 1, "cpu_threads": 1, "statistic": "median", "models": {}}
    for label, name in MODELS:
        if a.models and name not in a.models:
            continue
        if name in runs:
            model, _ = load_run_model(runs[name], name, trusted=a.trusted)
        else:
            model = build_model(name, 100).eval()
        graph = name in GRAPH_MODELS
        T = 50 if graph else a.seq_len
        w = single_input(model, graph)
        torch.set_num_threads(1)
        cpu = timed(w, torch.randn(1, T, 192), False, a.warmup, a.runs)
        g = None
        if gpu:
            g = timed(w.cuda(), torch.randn(1, T, 192, device="cuda"), True, a.warmup, a.runs)
            w.cpu()
        params = sum(q.numel() for q in model.parameters())
        out["models"][label] = {"model_name": name, "params": params, "T": T, "cpu_1thread": cpu, "gpu": g}
        print(f"{label:13s} {params / 1e6:6.3f}M  CPU(1 thread) {cpu['p50']:8.2f} ms"
              + (f"  GPU {g['p50']:6.2f} ms" if g else ""), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
