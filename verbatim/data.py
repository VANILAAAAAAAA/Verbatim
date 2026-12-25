"""Four-view inputs and the Hypersim training stream."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .observations import observe

SPLITS = Path(__file__).resolve().parents[1] / "splits"
SHAPES = {"raw": (4, 3, 512, 512), "K": (4, 3, 3), "T": (4, 4, 4), "Z": (4, 512, 512)}


def read_split(name):
    with (SPLITS / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_input(path):
    """Return raw in [-1, 1], K, T and Z as float32. View 0 is the target."""
    with np.load(path, allow_pickle=False) as f:
        raw, K, T, Z = (f[k] for k in SHAPES)
    if raw.dtype == np.uint8:
        raw = raw.astype(np.float32) / 127.5 - 1.0
    views = [np.ascontiguousarray(x, dtype=np.float32) for x in (raw, K, T, Z)]
    for x, (name, shape) in zip(views, SHAPES.items(), strict=True):
        if x.shape != shape:
            raise ValueError(f"{path}: {name} has shape {x.shape}, expected {shape}")
    return views


def read_seed(path, default=4242):
    with np.load(path, allow_pickle=False) as f:
        return int(f["seed"]) if "seed" in f else default


class TrainingSet:
    def __init__(self, root):
        self.root = Path(root)
        self.rows = {r["key"]: r for r in read_split("train.csv")}

    def views(self, key):
        return read_input(self.root / "inputs" / f"{key}.npz")

    def target(self, key):
        with Image.open(self.root / "clean" / f"{key}.png") as im:
            y = np.asarray(im.convert("RGB")).copy()
        return torch.from_numpy(y).permute(2, 0, 1).float() / 127.5 - 1.0

    def stream(self, seed, aligned=True):
        """Yield the four views, their masks and the clean target.

        The four kinds of sample cycle through: clean references, one reference with a
        foreign object, two blurred references, and one of each.
        """
        rng = np.random.default_rng(seed)
        while True:
            order = rng.permutation(list(self.rows)).tolist()
            for i, key in enumerate(order):
                raw, K, T, Z = self.views(key)
                kind = i % 4
                refs = rng.permutation([1, 2, 3]).tolist()
                if kind in (1, 3):
                    other = self.views(order[(i + 1) % len(order)])[0]
                    yy, xx = np.ogrid[:512, :512]
                    cy, cx = rng.integers(64, 448, 2)
                    ry, rx = rng.integers(64, 224, 2)
                    mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
                    raw[refs[0], :, mask] = other[refs[0], :, mask]
                if kind in (2, 3):
                    sigma = float(self.rows[key]["sigma"])
                    for j in refs[1:] if kind == 2 else refs[1:2]:
                        blurred = cv2.GaussianBlur(raw[j].transpose(1, 2, 0), (0, 0), sigma)
                        raw[j] = blurred.transpose(2, 0, 1)
                x, m, _ = observe(raw, K, T, Z, aligned)
                perm = [0] + rng.permutation([1, 2, 3]).tolist()
                yield x[perm], m[perm], self.target(key)[None].cuda()
