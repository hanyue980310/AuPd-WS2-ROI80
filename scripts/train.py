#!/usr/bin/env python3
"""Train a new model with the archived experimental AuPd recipe."""
import argparse
import os
from pathlib import Path
import sys


RELEASE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RELEASE / "data" / "aupd_training.h5")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new or empty directory")
    parser.add_argument("--smoke", action="store_true", help="One epoch on seven real AuPd pairs")
    parser.add_argument("--allow-gpu", action="store_true", help="Allow TensorFlow to select a GPU")
    args = parser.parse_args()

    sys.path.insert(0, str(RELEASE / "src"))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    if not args.allow_gpu:
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(6)
        tf.config.threading.set_inter_op_parallelism_threads(2)

    from pspi.training import train

    mode = "smoke" if args.smoke else "training"
    final = train(args.data, args.output_dir, smoke=args.smoke)
    print(f"Saved new {mode} checkpoint to {final}")


if __name__ == "__main__":
    main()
