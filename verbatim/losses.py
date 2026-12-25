"""Training objective: flow matching, view and image losses."""

import torch
import torch.nn.functional as F
from torch import nn

from .flow import VIEW_LAYERS, path_time, states, target_path, velocities, view_weights
from .observations import encode

CROP = 24  # latent pixels


def gradient_l1(x, y):
    return sum(F.l1_loss(x.diff(dim=d), y.diff(dim=d)) for d in (2, 3)) * 0.5


class ImageLoss(nn.Module):
    """L1, image gradients and normalized VGG-16 features at four layers."""

    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16

        self.vgg = vgg16(weights="IMAGENET1K_V1").features[:23].eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def perceptual(self, x, y):
        p = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5 - self.mean) / self.std
        q = ((y + 1.0) * 0.5 - self.mean) / self.std
        distances = []
        for i, layer in enumerate(self.vgg):
            p = layer(p)
            with torch.no_grad():
                q = layer(q)
            if i in (3, 8, 15, 22):
                d = F.normalize(p, dim=1) - F.normalize(q, dim=1)
                distances.append(0.5 * d.square().sum(1).mean())
        return torch.stack(distances).mean()

    def forward(self, x, y, margin=16):
        x, y = (a.float()[..., margin:-margin, margin:-margin] for a in (x, y))
        return F.l1_loss(x, y) + gradient_l1(x, y) + self.perceptual(x, y)


def view_loss(record, frames, truth):
    """Compare the clean target with the aligned views mixed by their attention weights."""
    w = view_weights(record).view(4, 1, 32, 1, 32, 1)
    read = (frames.reshape(4, 3, 32, 16, 32, 16) * w).sum(0).reshape(1, 3, 512, 512)
    return F.l1_loss(read, truth) + gradient_l1(read, truth)


def training_loss(net, image_loss, frames, masks, truth, rng, variant="verbatim"):
    joint = variant.startswith("joint")
    with torch.no_grad():
        c, ctl = encode(net.codec, frames, masks)
        clean = net.codec.encode(truth).float()
        t = path_time(torch.rand(1, generator=rng).cuda())
        eps = torch.randn(c.shape, generator=rng).cuda()
        z, goal = target_path(clean, c[:, :, 0].float(), eps[:, :, 0], t)

    layers = VIEW_LAYERS if variant == "verbatim" else ()
    v, record = velocities(net, states(c, z, eps, t), ctl, t, layers)
    if joint:
        goals = torch.cat((goal[:, :, None], eps[:, :, 1:] - c[:, :, 1:].float()), 2)
        flow = F.mse_loss(v, goals)
    else:
        flow = F.mse_loss(v[:, :, 0], goal)
    view = view_loss(record, frames, truth) if layers else flow.new_zeros(())

    y, x = torch.randint(0, 65 - CROP, (2,), generator=rng).tolist()
    estimate = z - t * v[:, :, 0]
    restored = net.codec.decode(estimate[:, :, y : y + CROP, x : x + CROP])
    image = image_loss(restored, truth[:, :, 8 * y : 8 * (y + CROP), 8 * x : 8 * (x + CROP)])
    loss = flow + view + (1.0 - t[0]) * image
    parts = {"loss": loss, "flow": flow, "view": view, "image": image}
    return loss, {k: float(x.detach()) for k, x in parts.items()}
