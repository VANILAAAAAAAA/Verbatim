"""Score the motion-blur benchmarks."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_motion import DATASETS, SETTINGS
from verbatim.data import read_split
from verbatim.metrics import measure, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("results", type=Path, help="folder of restored PNG files")
    p.add_argument("labels", type=Path, help="folder of clean <group>.png")
    p.add_argument("output", type=Path)
    p.add_argument("--group", help="one group")
    args = p.parse_args()

    rows = []
    for r in read_split("motion.csv"):
        if r["dataset"] != args.dataset or args.group not in (None, r["group"]):
            continue
        truth = np.asarray(Image.open(args.labels / f"{r['group']}.png"))
        pad = (512 - truth.shape[0]) // 2
        images = [
            np.asarray(Image.open(args.results / f"{r['group']}__{s}.png"))[pad : 512 - pad]
            for s in SETTINGS
        ]
        key = {"group": r["group"], "scene": r["scene"], "camera": r["camera"], "crop": r["target"]}
        scores = measure(images, truth)
        rows += [{"setting": s, **key, **m} for s, m in zip(SETTINGS, scores, strict=True)]
    report(args.output, rows)


if __name__ == "__main__":
    main()
