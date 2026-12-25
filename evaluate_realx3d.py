"""Score the RealX3D benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from verbatim import realx3d
from verbatim.metrics import measure, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="folder of restored PNG files")
    p.add_argument("labels", type=Path, help="folder with defocus_strong/<scene>/val")
    p.add_argument("output", type=Path)
    p.add_argument("--target", help="one target, for example Chocolate_0001")
    p.add_argument("--switch", action="store_true", help="score the outputs of --switch")
    p.add_argument("--view-weights", action="store_true", help="also average the view weights")
    args = p.parse_args()

    settings = ("clear1", "clear2", "clear3") if args.switch else realx3d.SETTINGS
    rows = []
    for r in realx3d.groups(args.target):
        if r["setting"] != "blurred":
            continue
        images = [np.asarray(Image.open(args.results / f"{r['id']}__{s}.png")) for s in settings]
        with Image.open(args.labels / r["target"].replace("/train/", "/val/")) as im:
            truth = realx3d.crop(im)
        key = {"scene": r["scene"], "camera": r["id"], "crop": r["id"]}
        for s, scores in zip(settings, measure(images, truth), strict=True):
            if args.view_weights:
                scores |= json.loads((args.results / f"{r['id']}__{s}.json").read_text())
            rows.append({"setting": s, **key, **scores})
    report(args.output, rows)


if __name__ == "__main__":
    main()
