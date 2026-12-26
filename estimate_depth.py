"""Add depth to four-view NPZ files that hold raw, K and T."""

import argparse
from pathlib import Path

import numpy as np

from verbatim import depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ file or folder of NPZ files")
    p.add_argument("output", type=Path, help="folder for the NPZ files with depth")
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    args = p.parse_args()

    paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
    model = depth.load_da3(args.da3)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        raw = arrays["raw"]
        K, T = (arrays[k].astype(np.float32) for k in ("K", "T"))
        Z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
        np.savez_compressed(args.output / path.name, **{**arrays, "K": K, "T": T, "Z": Z})
        print(args.output / path.name, flush=True)


if __name__ == "__main__":
    main()
