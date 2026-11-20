"""Parameter counts of every model at the paper's hyper-parameters (Tables 2 and 5).

    python scripts/eval/count_params.py [--num-classes 100]
"""

import argparse

import _common  # noqa: F401  (adds src/ to the path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-classes", type=int, default=100)
    a = p.parse_args(argv)
    from pocketsign.models import MODEL_NAMES, build_model, count_parameters

    for name in MODEL_NAMES:
        m = build_model(name, a.num_classes)
        extra = ""
        if hasattr(m, "importance_predictor"):
            extra = f"  (gate {count_parameters(m.importance_predictor):,})"
        print(f"{name:24s} {count_parameters(m):>10,}{extra}")


if __name__ == "__main__":
    main()
