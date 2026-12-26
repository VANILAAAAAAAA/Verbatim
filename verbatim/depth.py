"""Depth Anything 3 depth, scaled to the given cameras with triangulated SIFT matches."""

from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

DA3 = "depth-anything/DA3NESTED-GIANT-LARGE"
NEIGHBOURS = 32
GRID = 4  # pixels between the points of the local correction


def load_da3(path=DA3):
    try:
        from depth_anything_3.api import DepthAnything3
    except ModuleNotFoundError as e:
        if e.name != "depth_anything_3":
            raise
        raise SystemExit(
            "Depth Anything 3 is not installed here. Run this script with depth-env/bin/python, "
            "see Installation in README.md."
        ) from None

    return DepthAnything3.from_pretrained(str(path)).cuda().eval()


def estimate(model, raw, K, T):
    """Depth (4, 512, 512) of four uint8 views (4, 3, 512, 512)."""
    import torch

    with torch.no_grad():
        prediction = model.inference(
            [np.ascontiguousarray(im.transpose(1, 2, 0)) for im in raw],
            extrinsics=np.linalg.inv(T.astype(np.float64)).astype(np.float32),
            intrinsics=K.copy(),
            align_to_input_ext_scale=True,
            process_res=504,
        )
    depth = torch.from_numpy(np.asarray(prediction.depth, dtype=np.float32))[:, None]
    return torch.nn.functional.interpolate(
        depth, size=(512, 512), mode="bilinear", align_corners=False
    )[:, 0].numpy()


def calibrate(raw, K, T, depth):
    """Scale each depth map to the cameras, with one factor per view and a local correction."""
    evidence = _landmarks(raw, K, T)
    fits = [_robust_scale(p, z) for p, z in zip(evidence, depth, strict=True)]
    scale = np.array([s for _, s, _ in fits])
    mass = np.array([m for _, _, m in fits])
    # Views with few matches lean on the scale of the group.
    group = _weighted_median(scale, mass)
    scale = (scale * mass + group) / (mass + 1.0)
    out = depth.astype(np.float32).copy()
    for i, (samples, _, _) in enumerate(fits):
        local = _local_correction(samples, depth[i], scale[i]) if len(samples) else 0.0
        out[i] *= np.exp(scale[i] + local)
    return out


def _weighted_median(x, w):
    k = np.argsort(x)
    c = w[k].cumsum()
    if not len(c) or c[-1] <= 0:
        return 0.0
    return x[k[np.searchsorted(c, 0.5 * c[-1])]]


def _features(raw):
    sift = cv2.SIFT_create(contrastThreshold=0.01)
    for im in raw:
        gray = cv2.cvtColor(np.ascontiguousarray(im.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY)
        keypoints, f = sift.detectAndCompute(gray, None)
        if f is None or len(f) < 2:
            yield None
            continue
        xy = np.asarray([p.pt for p in keypoints], dtype=np.float64)
        yield xy, np.sqrt(f / np.maximum(f.sum(1, keepdims=True), 1.0))  # RootSIFT


def _match(f, g):
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(f, g, k=2)
    index = np.asarray([a.trainIdx for a, _ in pairs])
    ratio = np.asarray([a.distance / max(1e-10, b.distance) for a, b in pairs])
    return index, ratio


def _triangulate(i, j, features, K, T):
    """Mutual matches of views i and j as rows (x, y, z, quality, baseline) for each view.

    baseline is the image motion in pixels caused by a unit change of log depth.
    """
    if features[i] is None or features[j] is None:
        return None
    (a, fa), (b, fb) = features[i], features[j]
    m, ra = _match(fa, fb)
    n, rb = _match(fb, fa)
    mutual = n[m] == np.arange(len(m))
    if not mutual.any():
        return None
    u, v = a[mutual], b[m[mutual]]
    distinct = (1.0 - ra[mutual] ** 2) * (1.0 - rb[m[mutual]] ** 2)

    def camera(ix):
        R = T[ix, :3, :3].T
        return K[ix] @ np.c_[R, -R @ T[ix, :3, 3]]

    Pi, Pj = camera(i), camera(j)
    pts = cv2.triangulatePoints(Pi, Pj, u.T.copy(), v.T.copy()).T
    xyz = pts[:, :3] / np.where(abs(pts[:, 3:]) > 1e-10, pts[:, 3:], 1e-10)

    def reproject(ix, P, xy, other):
        local = (xyz - T[ix, :3, 3]) @ T[ix, :3, :3]
        uv = local @ K[ix].T
        h = np.where(uv[:, 2:] > 1e-9, uv[:, 2:], 1e-9)
        error = ((uv[:, :2] / h - xy) ** 2).sum(1)
        t = P[:, :3] @ (T[other, :3, 3] - T[ix, :3, 3])
        motion = (((t[None, :2] - xy * t[2]) / h) ** 2).sum(1)
        return local[:, 2], error, motion

    z1, e1, d1 = reproject(i, Pi, u, j)
    z2, e2, d2 = reproject(j, Pj, v, i)
    w = distinct / (1.0 + e1 + e2)
    d = np.sqrt(np.minimum(d1, d2))
    ok = (z1 > 0) & (z2 > 0) & np.isfinite(w) & (w > 0) & np.isfinite(d) & (d > 0)
    if not ok.any():
        return None
    return np.c_[u, z1, w, d][ok], np.c_[v, z2, w, d][ok]


def _landmarks(raw, K, T):
    K, T = K.astype(np.float64), T.astype(np.float64)
    features = list(_features(raw))
    points = [[] for _ in raw]
    for i, j in combinations(range(len(raw)), 2):
        pair = _triangulate(i, j, features, K, T)
        if pair is not None:
            points[i].append(pair[0])
            points[j].append(pair[1])
    return [np.concatenate(p) if p else np.empty((0, 5)) for p in points]


def _robust_scale(points, depth):
    """Weighted median of log(z / depth), refined by three Cauchy-weighted means.

    Returns rows (x, y, log depth, log ratio, weight), the log scale and the total weight.
    """
    h, w = depth.shape
    i, j = np.rint(points[:, :2]).astype(int).T
    estimated = depth[j.clip(0, h - 1), i.clip(0, w - 1)]
    valid = (estimated > 0) & np.isfinite(estimated)
    points, estimated = points[valid], estimated[valid]
    if len(points) == 0:
        return np.empty((0, 5)), 0.0, 0.0
    z, quality, baseline = points[:, 2:].T
    ratio = np.log(z / estimated)
    precision = quality * (baseline / (1.0 + baseline))
    center = _weighted_median(ratio, precision)
    mad = _weighted_median(abs(ratio - center), precision)
    var = (1.4826 * mad) ** 2 + 1.0 / np.maximum(baseline, 1e-6) ** 2
    for _ in range(3):
        weight = precision / (1.0 + (ratio - center) ** 2 / var)
        center = (weight @ ratio) / max(1e-30, weight.sum())
    return np.c_[points[:, :2], np.log(estimated), ratio, weight], center, weight.sum()


def _local_correction(samples, depth, center):
    """Residual log scale, interpolated from the nearest matches in image position and depth."""
    h, w = depth.shape
    size = max(h, w)
    x, y = np.meshgrid(np.arange(GRID // 2, w, GRID), np.arange(GRID // 2, h, GRID))
    query = np.c_[x.ravel(), y.ravel(), (np.log(depth[y, x].clip(1e-8)) * size).ravel()]
    cloud = samples[:, :3].copy()
    cloud[:, 2] *= size
    k = min(len(samples), NEIGHBOURS)
    distance, index = cKDTree(cloud).query(query, k=k)
    near = samples[index.reshape(len(query), k)]
    weight = near[:, :, 4] / (1.0 + distance.reshape(len(query), k) ** 2)
    prior = samples[:, 4].sum() / float(w * h)
    residual = (weight * (near[:, :, 3] - center)).sum(1) / (weight.sum(1) + prior + 1e-30)
    residual = residual.reshape(x.shape).astype(np.float32)
    return cv2.resize(residual, (w, h), interpolation=cv2.INTER_LINEAR)
