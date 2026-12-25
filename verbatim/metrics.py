"""Image metrics and the averages over crops, cameras and scenes."""

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch


def ssim(x, y):
    """RGB SSIM with an 11 x 11 Gaussian window, without the border."""

    def blur(v):
        return cv2.GaussianBlur(v, (11, 11), 1.5)[5:-5, 5:-5]

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(
        np.mean((2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))
    )


@lru_cache(1)
def _networks():
    import DISTS_pytorch
    import lpips

    alex = lpips.LPIPS(net="alex", version="0.1", verbose=False)
    dists = DISTS_pytorch.DISTS(load_weights=False)
    weights = torch.load(
        Path(DISTS_pytorch.__file__).parent / "weights.pt", map_location="cpu", weights_only=True
    )
    with torch.no_grad():
        dists.alpha.copy_(weights["alpha"])
        dists.beta.copy_(weights["beta"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return [net.eval().requires_grad_(False).to(device) for net in (alex, dists)]


@torch.no_grad()
def measure(images, truth):
    """Score uint8 RGB images (H, W, 3) against the clean image."""
    alex, dists = _networks()
    device = next(alex.parameters()).device
    x = torch.from_numpy(np.stack([*images, truth])).permute(0, 3, 1, 2).contiguous()
    x = x.to(device).float()
    x, y = x[:-1], x[-1:].expand(len(images), -1, -1, -1)
    lp = alex(x / 127.5 - 1, y / 127.5 - 1).view(-1).tolist()
    ds = dists(x / 255, y / 255).view(-1).tolist()
    truth = truth.astype(np.float64)
    rows = []
    for image, l, d in zip(images, lp, ds, strict=True):
        image = image.astype(np.float64)
        psnr = float(10 * np.log10(255.0**2 / np.mean((image - truth) ** 2)))
        rows.append({"psnr": psnr, "ssim": ssim(image, truth), "lpips": l, "dists": d})
    return rows


def average(rows, keys):
    parts = defaultdict(list)
    for r in rows:
        parts[tuple(r[k] for k in keys)].append(r)
    scores = [k for k, v in rows[0].items() if isinstance(v, float)]
    return [
        dict(zip(keys, k, strict=True)) | {m: fmean(r[m] for r in part) for m in scores}
        for k, part in parts.items()
    ]


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output, rows):
    """Write per-image, per-scene and mean scores, with equal weight per crop, camera and scene."""
    scenes = rows
    for keys in (["scene", "camera", "crop"], ["scene", "camera"], ["scene"]):
        scenes = average(scenes, ["setting", *keys])
    mean = average(scenes, ["setting"])
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("images", rows), ("scenes", scenes), ("mean", mean)):
        write_csv(output / f"{name}.csv", table)
    for r in mean:
        print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else v for k, v in r.items()))
