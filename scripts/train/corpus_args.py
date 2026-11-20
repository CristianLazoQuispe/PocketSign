"""Print the split / class flags of one corpus of configs/corpora.yaml for scripts/train.py.

    python scripts/train/corpus_args.py LSP-132
    --training_set_path=<...>/combined132-96-Train.hdf5 ... --num_classes=132 --is_right_dominant=1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pocketsign.config import corpora, split_path  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    known = corpora()
    if len(argv) != 1 or argv[0] not in known:
        raise SystemExit(f"usage: corpus_args.py <{'|'.join(known)}>")
    name = argv[0]
    c = known[name]
    flags = [
        f"--training_set_path={split_path(name, 'train')}",
        f"--validation_set_path={split_path(name, 'val')}",
        f"--testing_set_path={split_path(name, 'test')}",
        f"--num_classes={c['num_classes']}",
        f"--is_right_dominant={c['is_right_dominant']}",
    ]
    print(" ".join(flags))


if __name__ == "__main__":
    main()
