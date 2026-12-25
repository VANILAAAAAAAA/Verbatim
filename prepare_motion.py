"""Write the four-view inputs of the motion-blur benchmarks.

In the setting blurred, all four views are blurred. In clear, only the target is.
"""

import argparse
from pathlib import Path

import numpy as np

from verbatim import depth
from verbatim.data import read_split

DATASETS = ("ETH3D", "Hypersim", "ScanNet++_iPhone")
SETTINGS = ("blurred", "clear")


def read_group(path):
    """Return the views of both settings, K and T. Phone frames are padded to 512 rows."""
    with np.load(path) as f:
        blurred, refs, K, T = (f[k] for k in ("lo", "refs", "K", "T"))
    settings = {}
    clear = np.concatenate([blurred[:1], refs])
    for setting, views in zip(SETTINGS, (blurred, clear), strict=True):
        pad = (512 - views.shape[1]) // 2
        views = np.pad(views, ((0, 0), (pad, pad), (0, 0), (0, 0)), mode="edge")
        settings[setting] = np.ascontiguousarray(views.transpose(0, 3, 1, 2))
    return settings, K, T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("inputs", type=Path, help="folder of <group>.npz with lo, refs, K and T")
    p.add_argument("output", type=Path)
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    p.add_argument("--group", help="one group")
    args = p.parse_args()

    rows = [r for r in read_split("motion.csv") if r["dataset"] == args.dataset]
    rows = [r for r in rows if args.group in (None, r["group"])]
    model = depth.load_da3(args.da3)
    args.output.mkdir(parents=True, exist_ok=True)
    for r in rows:
        settings, K, T = read_group(args.inputs / f"{r['group']}.npz")
        for setting, raw in settings.items():
            z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
            path = args.output / f"{r['group']}__{setting}.npz"
            np.savez_compressed(path, raw=raw, K=K, T=T, Z=z, seed=int(r["seed"]))
            print(path.stem, flush=True)


if __name__ == "__main__":
    main()
