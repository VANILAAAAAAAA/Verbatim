"""Cut the four-view groups listed in splits/ from the official downloads.

A benchmark becomes groups/<group>.npz and labels/<group>.png, and the training groups become
inputs/<key>.npz and clean/<key>.png. DATA.md describes the downloads.
"""

import argparse
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from verbatim import depth, realx3d
from verbatim.data import SPLITS, read_split

VIEWS = ("target", "ref1", "ref2", "ref3")
FULL, SMALL = (1920, 1440), (512, 384)  # ScanNet++ iPhone frames


def blur(image, kernel, border=cv2.BORDER_REFLECT):
    out = cv2.filter2D(image.astype(np.float32), -1, kernel, borderType=border)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def tone_map(path, scale):
    """The tone mapping of Hypersim's scene_generate_images_tonemap.py."""
    import h5py

    with h5py.File(path) as f:
        rgb = f["dataset"][:].astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        image = np.clip(np.power(np.maximum(scale * rgb, 0), 1 / 2.2), 0, 1)
    return Image.fromarray((image * 255).astype(np.uint8))


class Crops:
    """512 x 512 crops of ETH3D and Hypersim with their cameras, from views.csv."""

    def __init__(self, root):
        self.root = root
        self.rows = {r["view"]: r for r in read_split("views.csv")}

    def image(self, view):
        r = self.rows[view]
        path = self.root / r["file"]
        if r["tonemap_scale"]:
            image = tone_map(path, float(r["tonemap_scale"]))
        else:
            image = Image.open(path).convert("RGB")
        x, y, side = (int(r[k]) for k in ("x", "y", "side"))
        image = image.crop((x, y, x + side, y + side))
        return np.asarray(image.resize((512, 512), Image.Resampling.BICUBIC))

    def load(self, row):
        views = [row[k] for k in VIEWS]
        K = [[self.rows[v][f"k{i}{j}"] for i in range(3) for j in range(3)] for v in views]
        T = [[self.rows[v][f"t{i}{j}"] for i in range(3) for j in range(4)] for v in views]
        K = np.array(K, np.float32).reshape(4, 3, 3)
        T = np.array(T, np.float32).reshape(4, 3, 4)
        T = np.concatenate([T, np.tile(np.float32([[[0, 0, 0, 1]]]), (4, 1, 1))], 1)
        return np.stack([self.image(v) for v in views]), K, T


class Phone:
    """Undistorted ScanNet++ iPhone frames with their COLMAP cameras."""

    def __init__(self, root):
        self.root = root

    @lru_cache(1)
    def scene(self, name):
        """Return the undistortion maps, the intrinsics and the poses of a scene."""
        folder = self.root / name / "merge_dslr_iphone/colmap/sparse_render_rgb"
        intrinsics, images = read_colmap(folder)
        images = {n: v for n, v in images.items() if n.startswith("iphone/")}
        (camera,) = {c for c, _ in images.values()}
        fx, fy, cx, cy, *distortion = intrinsics[camera]
        K, D = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(distortion)
        new, _ = cv2.getOptimalNewCameraMatrix(K, D, FULL, 0, FULL)
        maps = cv2.initUndistortRectifyMap(K, D, None, new, FULL, cv2.CV_16SC2)
        s = SMALL[0] / FULL[0]
        pad = (512 - SMALL[1]) // 2  # prepare_motion.py pads the frames to 512 rows
        resize = np.array([[s, 0, 0.5 * s - 0.5], [0, s, pad + 0.5 * s - 0.5], [0, 0, 1]])
        return maps, (resize @ new).astype(np.float32), {n: T for n, (_, T) in images.items()}

    def image(self, root, file):
        data = np.fromfile(root / file, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        maps, _, _ = self.scene(file.split("/")[0])
        image = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(image, SMALL, interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def load(self, row, root=None):
        files = [row[k] for k in VIEWS]
        _, K, poses = self.scene(row["scene"])
        T = np.stack([poses[f.split("/images/")[1]] for f in files])
        return np.stack([self.image(root or self.root, f) for f in files]), np.stack([K] * 4), T


def read_colmap(folder):
    """Return {camera: parameters} and {image: (camera, camera-to-world matrix)}."""
    cameras, images = {}, {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            camera, model, _, _ = struct.unpack("<iiQQ", f.read(24))
            n = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
            cameras[camera] = struct.unpack(f"<{n}d", f.read(8 * n))
    with (folder / "images.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, *pose, camera = struct.unpack("<i7di", f.read(64))
            name = b"".join(iter(lambda: f.read(1), b"\0")).decode()
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            keys = ("qw", "qx", "qy", "qz", "tx", "ty", "tz")
            images[name] = camera, realx3d.pose(dict(zip(keys, pose, strict=True)))
    return cameras, images


def benchmark(args, kernels):
    phone = args.dataset == "ScanNet++_iPhone"
    source = Phone(args.root) if phone else Crops(args.root)
    for row in read_split("motion.csv"):
        if row["dataset"] != args.dataset or args.group not in (None, row["group"]):
            continue
        clean, K, T = source.load(row)
        if phone:
            blurred = source.load(row, args.blurred)[0]
        else:
            blurred = np.stack(
                [blur(im, kernels[row[k]]) for im, k in zip(clean, VIEWS, strict=True)]
            )
        yield row["group"], clean[0], {"lo": blurred, "refs": clean[1:], "K": K, "T": T}


def training(args, kernels):
    model = depth.load_da3(args.da3)
    source = Crops(args.root)
    for row in read_split("train.csv"):
        if args.group not in (None, row["key"]):
            continue
        clean, K, T = source.load(row)
        raw = clean.copy()
        if row["blur"] == "gauss":
            image = clean[0].astype(np.float32)
            image = cv2.GaussianBlur(
                image, (0, 0), float(row["sigma"]), borderType=cv2.BORDER_REFLECT
            )
            raw[0] = np.rint(image)
        else:
            raw[0] = blur(clean[0], kernels[row["key"]], cv2.BORDER_REFLECT_101)
        raw = np.ascontiguousarray(raw.transpose(0, 3, 1, 2))
        Z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
        yield row["key"], clean[0], {"raw": raw, "K": K, "T": T, "Z": Z}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("ETH3D", "Hypersim", "ScanNet++_iPhone", "train"))
    p.add_argument("root", type=Path, help="folder that holds the scene folders")
    p.add_argument("output", type=Path)
    p.add_argument("--blurred", type=Path, help="scannetpp folder of GARD-eval-bench")
    p.add_argument("--da3", default=depth.DA3, help="DA3 folder or model id, for train")
    p.add_argument("--group", help="one group")
    args = p.parse_args()
    if args.dataset == "ScanNet++_iPhone" and args.blurred is None:
        p.error("ScanNet++_iPhone needs --blurred")

    make, *folders = {"train": (training, "inputs", "clean")}.get(
        args.dataset, (benchmark, "groups", "labels")
    )
    inputs, labels = (args.output / f for f in folders)
    for folder in (inputs, labels):
        folder.mkdir(parents=True, exist_ok=True)
    with np.load(SPLITS / "kernels.npz") as kernels:
        for name, clean, arrays in make(args, kernels):
            np.savez_compressed(inputs / f"{name}.npz", **arrays)
            Image.fromarray(clean).save(labels / f"{name}.png")
            print(name, flush=True)


if __name__ == "__main__":
    main()
