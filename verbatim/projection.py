"""Forward projection of a view into another camera, and the image filters around it.

Cameras are OpenCV camera-to-world matrices T with intrinsics K for integer pixel centres.
"""

import torch
import torch.nn.functional as F

SUPERSAMPLE = 2  # samples per pixel along each axis
SAME_SURFACE = 0.01  # relative depth range averaged at a target pixel
DEPTH_EDGE = 0.05  # relative depth step treated as an edge when sampling depth
DEPTH_AGREE = 0.05  # relative depth range of the neighbours that fill a crack
MIP_LEVELS = 4


def _rays(K, xs, ys):
    """Camera rays (n, 3) of pixel positions, scaled to z = 1."""
    p = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    r = p @ torch.linalg.inv(K).T
    return r / r[:, 2:3]


def _sample_depth(depth, xs, ys):
    """Bilinear depth at sub-pixel positions, nearest across depth edges, 0 where invalid."""
    h, w = depth.shape
    g = torch.stack([(xs + 0.5) / w * 2 - 1, (ys + 0.5) / h * 2 - 1], -1).view(1, 1, -1, 2)
    d = depth.view(1, 1, h, w)
    near = F.grid_sample(d, g, mode="nearest", align_corners=False).view(-1)
    valid = F.grid_sample((d > 0).float(), g, mode="bilinear", align_corners=False).view(-1)
    bil = F.grid_sample(d, g, mode="bilinear", align_corners=False).view(-1)
    use_bil = (valid > 0.999) & ((bil - near).abs() <= DEPTH_EDGE * near)
    return torch.where(near > 0, torch.where(use_bil, bil, near), torch.zeros_like(near))


def _to_target(depth_j, K_j, T_j, T_i, ss):
    """Supersampled points of view j: positions xs, ys in j and coordinates (n, 3) in camera i."""
    h, w = depth_j.shape
    dev = depth_j.device
    o = (torch.arange(ss, device=dev, dtype=torch.float32) + 0.5) / ss - 0.5
    ys = (torch.arange(h, device=dev, dtype=torch.float32)[:, None] + o[None]).reshape(-1)
    xs = (torch.arange(w, device=dev, dtype=torch.float32)[:, None] + o[None]).reshape(-1)
    ys, xs = torch.meshgrid(ys, xs, indexing="ij")
    xs, ys = xs.reshape(-1), ys.reshape(-1)
    z = _sample_depth(depth_j, xs, ys)
    keep = z > 0
    xs, ys, z = xs[keep], ys[keep], z[keep]
    Xj = _rays(K_j, xs, ys) * z[:, None]
    R_j, t_j, R_i, t_i = T_j[:3, :3], T_j[:3, 3], T_i[:3, :3], T_i[:3, 3]
    return xs, ys, (Xj @ R_j.T + (t_j - t_i)) @ R_i


def splat(depth_j, K_j, T_j, K_i, T_i, size=(512, 512), ss=SUPERSAMPLE):
    """Splat view j into camera i.

    Returns the position in j seen by every pixel of i (2, H, W), a validity mask (H, W)
    and the depth in i (H, W).
    """
    H, W = size
    dev = depth_j.device
    xs, ys, Xi = _to_target(depth_j, K_j, T_j, T_i, ss)
    q = Xi @ K_i.T
    front = (Xi[:, 2] > 1e-6) & (q[:, 2] > 1e-9)
    iu = torch.round(q[:, 0] / q[:, 2].clamp_min(1e-9))
    iv = torch.round(q[:, 1] / q[:, 2].clamp_min(1e-9))
    inside = front & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    idx = (iv[inside] * W + iu[inside]).long()
    zi, sx, sy = Xi[inside, 2], xs[inside], ys[inside]
    zbuf = torch.full((H * W,), float("inf"), device=dev).scatter_reduce(
        0, idx, zi, "amin", include_self=True
    )
    win = zi <= zbuf[idx] * (1 + SAME_SURFACE)
    cnt = torch.zeros(H * W, device=dev).index_add_(0, idx[win], torch.ones_like(zi[win]))
    acc = torch.zeros(3, H * W, device=dev)
    for c, val in enumerate((sx, sy, zi)):
        acc[c].index_add_(0, idx[win], val[win])
    valid = cnt > 0
    src = torch.where(valid, acc / cnt.clamp_min(1), torch.zeros_like(acc)).view(3, H, W)
    src, valid = _fill_cracks(src, valid.view(H, W))
    return src[:2], valid, src[2]


def _fill_cracks(src, valid, min_neighbours=6):
    """Fill a pixel with the mean of its 8 neighbours if enough are valid and agree in depth."""
    H, W = valid.shape
    v = valid.float().view(1, 1, H, W)
    nb = F.unfold(torch.cat([src.view(1, 3, H, W) * v, v], 1), 3, padding=1).view(4, 9, H, W)
    nb = torch.cat([nb[:, :4], nb[:, 5:]], 1)
    n = nb[3].sum(0)
    zs = nb[2]
    zmax = torch.where(nb[3] > 0, zs, torch.full_like(zs, -float("inf"))).amax(0)
    zmin = torch.where(nb[3] > 0, zs, torch.full_like(zs, float("inf"))).amin(0)
    ok = (~valid) & (n >= min_neighbours) & (zmax <= zmin * (1 + DEPTH_AGREE))
    mean = nb[:3].sum(1) / n.clamp_min(1)
    return torch.where(ok[None], mean, src), valid | ok


def local_scale(src, valid):
    """Pixels of j per pixel of i, the square root of the Jacobian determinant of src.

    Central differences where both neighbours are valid, one-sided otherwise, 1 if undefined.
    """
    out = []
    for dim in (2, 1):
        f = torch.roll(src, -1, dim) - src
        b = src - torch.roll(src, 1, dim)
        vf = valid & torch.roll(valid, -1, dim - 1)
        vb = valid & torch.roll(valid, 1, dim - 1)
        one_sided = torch.where(vf[None], f, torch.where(vb[None], b, torch.zeros_like(f)))
        out.append((torch.where((vf & vb)[None], (f + b) / 2, one_sided), vf | vb))
    (dx, okx), (dy, oky) = out
    s = (dx[0] * dy[1] - dy[0] * dx[1]).abs().sqrt()
    ok = okx & oky & valid & torch.isfinite(s) & (s > 0)
    return torch.where(ok, s, torch.ones_like(s))


def warp(image, src, valid, scale):
    """Sample image (C, h, w) at src with bicubic filtering, at mip level log2(scale)."""
    C, h, w = image.shape
    H, W = valid.shape
    g = torch.stack([(src[0] + 0.5) / w * 2 - 1, (src[1] + 0.5) / h * 2 - 1], -1)[None]
    pyramid = [image[None]]
    for _ in range(MIP_LEVELS - 1):
        pyramid.append(F.avg_pool2d(pyramid[-1], 2))
    samples = torch.stack(
        [
            F.grid_sample(p, g, mode="bicubic", padding_mode="border", align_corners=False)[0]
            for p in pyramid
        ]
    )
    level = torch.log2(scale.clamp_min(1.0)).clamp(0, MIP_LEVELS - 1)
    lo = level.floor().long()
    hi = (lo + 1).clamp(max=MIP_LEVELS - 1)
    frac = (level - lo.float())[None]
    a = samples.gather(0, lo[None, None].expand(1, C, H, W))[0]
    b = samples.gather(0, hi[None, None].expand(1, C, H, W))[0]
    return ((1 - frac) * a + frac * b) * valid[None].float()


def close_pinholes(image, filled, passes=2):
    """Fill a pixel with the mean of its 3 x 3 window if at least 5 of them are filled."""
    for _ in range(passes):
        w = filled[None, None].float()
        cnt = F.avg_pool2d(w, 3, 1, 1) * 9
        s = F.avg_pool2d(image[None].float() * w, 3, 1, 1) * 9
        take = (~filled) & (cnt[0, 0] >= 5)
        image = torch.where(take[None], s[0] / cnt[0].clamp_min(1), image.float())
        filled = filled | take
    return image, filled


def gaussian(x, sigma):
    """Gaussian blur of (C, H, W) with reflect padding."""
    r = int(3 * sigma)
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(k**2) / (2 * sigma * sigma))
    k = k / k.sum()
    C = x.shape[0]
    y = F.pad(x[None].float(), (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    return F.conv2d(y, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)[0]
