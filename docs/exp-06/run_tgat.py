"""Run the existing FAST LASTFM/TGAT trainer with one of two fixed feature tables."""

import argparse
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

from id_features import DEFAULT_BITS, feature_tables


FAST_DIR = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("uniform", "id"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bits", type=int, default=DEFAULT_BITS, metavar="B")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 1 <= args.bits <= 25:
        parser.error("--bits must be between 1 and 25")

    sys.path[:0] = [str(FAST_DIR / "getFastAgg/build/esm-local"), str(FAST_DIR)]
    import utils

    def load_lastfm(dataset, edge_width, node_width):
        with np.load(Path("DATA") / dataset / "ext_full.npz") as graph:
            node_count = len(graph["indptr"]) - 1
            edge_count = int(graph["eid"].max()) + 1
        return feature_tables(
            node_count, edge_count, node_width, edge_width, mode=args.mode, bits=args.bits,
        )

    original_load = utils.load_feat
    original_argv = sys.argv
    original_dir = Path.cwd()
    train = FAST_DIR / "train.py"
    with TemporaryDirectory(prefix="fast-tgat-id-features-") as workspace:
        work = Path(workspace)
        (work / "config").symlink_to(FAST_DIR / "config", target_is_directory=True)
        data = work / "DATA" / "LASTFM"
        data.mkdir(parents=True)
        source = FAST_DIR / "DATA" / "LASTFM"
        for name in ("edges.csv", "ext_full.npz"):
            (data / name).symlink_to(source / name)
        # Copy the existing binding as experiment input. Any generated files stay local.
        binding = Path("2000/bind/8/static_8.npy")
        if (source / binding).exists():
            (data / binding).parent.mkdir(parents=True)
            (data / binding).write_bytes((source / binding).read_bytes())

        sys.argv = [
            str(train), "--data", "LASTFM", "--model_name", "TGAT", "--epochNum", str(args.epochs),
            "--batch_size", "2000", "--threadNum", "8", "--cache_method", "2", "--cache_ratio", "0.2",
            "--csr_out", "1", "--fast_agg", "1", "--fast_esm", "1", "--slim_trans", "2",
            "--thread_bind", "4", "--fused_kv", "--fused_adam", "--host_cache_fetch", "--async_esm",
            "--tqdm_on", "0",
        ]
        utils.load_feat = load_lastfm
        try:
            os.chdir(work)
            print(f"Feature mode: {args.mode}" + (f", random bits: {args.bits}" if args.mode == "id" else ""))
            runpy.run_path(str(train), run_name="__main__")
        finally:
            os.chdir(original_dir)
            sys.argv = original_argv
            utils.load_feat = original_load


if __name__ == "__main__":
    main()
