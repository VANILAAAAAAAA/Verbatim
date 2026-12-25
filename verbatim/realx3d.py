"""RealX3D photographs and COLMAP cameras as four-view groups.

The target and its references are 1024 pixel centre crops resized to 512. Depth is estimated
on the full photographs, resized to 512 x 340 and padded to a square, then cut to the crop.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .data import read_split

SETTINGS = ("blurred", "one_clear", "clear")


def groups(target=None):
    rows = [r for r in read_split("realx3d.csv") if target in (None, r["id"])]
    if not rows:
        raise ValueError(f"Unknown target {target}")
    return rows


def cameras():
    return {r["file"]: r for r in read_split("realx3d_cameras.csv")}


def center(w, h):
    return (w - 1024) // 2, (h - 1024) // 2


def crop(image):
    x, y = center(*image.size)
    image = image.crop((x, y, x + 1024, y + 1024))
    return np.asarray(image.resize((512, 512), Image.Resampling.LANCZOS))


def pose(cam):
    """Camera-to-world matrix of a COLMAP world-to-camera quaternion and translation."""
    w, x, y, z, *t = (float(cam[k]) for k in ("qw", "qx", "qy", "qz", "tx", "ty", "tz"))
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ np.array(t)
    return out.astype(np.float32)


def intrinsics(cam):
    fx, fy, cx, cy = (float(cam[k]) for k in ("fx", "fy", "cx", "cy"))
    w, h = int(cam["width"]), int(cam["height"])
    x, y = center(w, h)
    full = [[fx * 512 / w, 0, cx * 512 / w - 0.5], [0, fy * 340 / h, cy * 340 / h + 85.5]]
    patch = [[fx * 0.5, 0, (cx - x) * 0.5 - 0.5], [0, fy * 0.5, (cy - y) * 0.5 - 0.5]]
    return [np.array([*K, [0, 0, 1]], dtype=np.float32) for K in (full, patch)]


@lru_cache(32)
def photograph(path):
    with Image.open(path) as im:
        small = np.asarray(im.resize((512, 340), Image.Resampling.LANCZOS))
        patch = crop(im)
    full = np.pad(small, ((86, 86), (0, 0), (0, 0)), mode="edge")
    return full.transpose(2, 0, 1), patch.transpose(2, 0, 1)


def load(root, cams, row):
    """Return (raw, K, T) of the full photographs and of the crops."""
    views = [cams[row[k]] for k in ("target", "ref1", "ref2", "ref3")]
    images = [photograph(root / v["file"]) for v in views]
    K = [intrinsics(v) for v in views]
    T = np.stack([pose(v) for v in views])
    return [(np.stack([im[n] for im in images]), np.stack([k[n] for k in K]), T) for n in (0, 1)]


def crop_depth(K_full, K_patch, depth):
    """Resample full-frame depth into the crops, linearly in inverse depth."""
    out = []
    for A, B, z in zip(K_full, K_patch, depth, strict=True):
        H = B.astype(np.float64) @ np.linalg.inv(A.astype(np.float64))
        inverse = cv2.warpPerspective(
            1.0 / z, H, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        out.append(1.0 / inverse)
    return np.stack(out).astype(np.float32)
