"""Flow matching from the blurred target to the clean target, and the Euler sampler."""

import math
from itertools import pairwise

import torch

STEPS = 25
VIEW_LAYERS = (17, 24)  # layers whose attention selects the view


def path_time(u, shift=3.0):
    """Map u in [0, 1] to the time t in [0, 1/2], with more weight on noisy times."""
    s = shift * u / (1 + (shift - 1) * u)
    return s / (1 + s)


def target_path(clean, blurred, eps, t):
    """State and velocity on the straight line from the clean latent at t = 0 to the mean of
    the blurred latent and noise at t = 1/2."""
    v = eps + blurred - 2.0 * clean
    return clean + t * v, v


def states(c, z, eps, t):
    """Target state z next to the references c noised to time t."""
    time = t.reshape(-1, 1, 1, 1, 1)
    refs = (1.0 - time) * c[:, :, 1:].float() + time * eps[:, :, 1:]
    return torch.cat((z[:, :, None], refs), 2)


def velocities(net, x, ctl, t, layers=()):
    """Velocity of every view, and the queries and keys of the listed layers."""
    net.record = {}
    net.layers = set(layers)
    v = net.transformer(
        hidden_states=x.to(torch.bfloat16),
        timestep=(t * 1000).float(),
        encoder_hidden_states=net.text.expand(x.shape[0], -1, -1),
        control_hidden_states=ctl,
        control_hidden_states_scale=None,
        return_dict=False,
    )[0]
    return v.float(), net.record


def view_weights(record):
    """Weights (4, 32, 32) with which each target token reads the four views at its position.

    They are the softmax of its query with the four keys, averaged over heads and layers.
    """
    weights = []
    for q, k in record.values():
        h, d = q.shape[2:]
        score = (q[:, :1024].float().unsqueeze(1) * k.reshape(1, 4, 1024, h, d).float()).sum(-1)
        weights.append((score / math.sqrt(d)).softmax(1).mean(-1).view(4, 32, 32))
    return torch.stack(weights).mean(0)


@torch.no_grad()
def predict(net, c, ctl, seed, joint=False):
    """Sample the target latent and average the view weights over the steps.

    Only the target is integrated, and the references are rebuilt from their own latents at
    each time. With joint, all four views are integrated.
    """
    eps = torch.randn(c.shape, generator=torch.Generator().manual_seed(seed)).to(c.device)
    z = (c.float() + eps) * 0.5
    if not joint:
        z = z[:, :, 0]
    times = path_time(torch.linspace(1.0, 0.0, STEPS + 1, dtype=torch.float64)).tolist()
    weights = []
    for t, next_t in pairwise(times):
        time = torch.full((1,), t, device=c.device)
        x = z if joint else states(c, z, eps, time)
        v, record = velocities(net, x, ctl, time, VIEW_LAYERS)
        weights.append(view_weights(record))
        z = z + (next_t - t) * (v if joint else v[:, :, 0])
    return z[:, :, 0].contiguous() if joint else z, torch.stack(weights).mean(0)
