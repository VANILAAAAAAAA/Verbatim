"""Write the four-view inputs of the RealX3D benchmark.

The settings differ in the references: blurred, one_clear and clear.
"""

import argparse
from pathlib import Path

import numpy as np

from verbatim import depth, realx3d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="folder with dynamic/ and defocus_strong/ of data_4")
    p.add_argument("output", type=Path)
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id")
    p.add_argument("--target", help="one target, for example Chocolate_0001")
    p.add_argument(
        "--switch",
        action="store_true",
        help="clear one reference at a time and keep the depth of the blurred setting",
    )
    args = p.parse_args()

    rows = {r["group"]: r for r in realx3d.groups(args.target)}
    cams = realx3d.cameras()
    model = depth.load_da3(args.da3)
    args.output.mkdir(parents=True, exist_ok=True)
    for group, row in rows.items():
        if args.switch and row["setting"] != "blurred":
            continue
        full, (raw, K, T) = realx3d.load(args.raw, cams, row)
        z = depth.calibrate(*full, depth.estimate(model, *full))
        z = realx3d.crop_depth(full[1], K, z)
        outputs = {group: raw}
        if args.switch:
            clear = realx3d.load(args.raw, cams, rows[f"{row['id']}__clear"])[1][0]
            outputs = {}
            for slot in (1, 2, 3):
                outputs[f"{row['id']}__clear{slot}"] = views = raw.copy()
                views[slot] = clear[slot]
        for name, views in outputs.items():
            path = args.output / f"{name}.npz"
            np.savez_compressed(path, raw=views, K=K, T=T, Z=z, seed=int(row["seed"]))
        print(group, flush=True)


if __name__ == "__main__":
    main()
