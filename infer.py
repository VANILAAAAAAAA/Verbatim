"""Restore the first view of four-view inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from verbatim import VARIANTS
from verbatim.data import read_input, read_seed
from verbatim.flow import predict
from verbatim.model import WEIGHTS, Network
from verbatim.observations import encode, observe


@torch.no_grad()
def restore(net, views, seed, variant="verbatim", no_alignment=False, update_all=False):
    """Return the restored target and the mean weight of each input view."""
    raw, K, T, Z = views
    if no_alignment:  # all views in the camera of the target
        K, T = (np.repeat(x[:1], 4, axis=0) for x in (K, T))
    frames, masks, order = observe(raw, K, T, Z, aligned=variant != "joint_unaligned")
    c, ctl = encode(net.codec, frames, masks)
    z, weights = predict(net, c, ctl, seed, joint=update_all or variant.startswith("joint"))
    rgb = net.codec.decode(z)[0].float()
    rgb = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte()
    weights = dict(zip(order, weights.mean((1, 2)).tolist(), strict=True))
    weights = {name: weights[i] for i, name in enumerate(("target", "ref1", "ref2", "ref3"))}
    return Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy()), weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ file or folder of NPZ files")
    p.add_argument("output", type=Path, help="folder for the restored PNG files")
    p.add_argument("--base", type=Path, required=True, help="Wan2.1-VACE-1.3B-diffusers folder")
    p.add_argument("--variant", choices=VARIANTS, default="verbatim")
    p.add_argument("--weights", type=Path, help="LoRA weights, default: those of the variant")
    p.add_argument("--seed", type=int, help="default: the seed of the input file, or 4242")
    p.add_argument(
        "--view-weights", action="store_true", help="write the mean weight of each view as JSON"
    )
    p.add_argument("--no-alignment", action="store_true", help="do not reproject the references")
    p.add_argument("--update-all", action="store_true", help="update all four views in sampling")
    args = p.parse_args()

    paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
    net = Network(args.base, args.weights or WEIGHTS / f"{args.variant}.safetensors")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        seed = read_seed(path) if args.seed is None else args.seed
        image, weights = restore(
            net, read_input(path), seed, args.variant, args.no_alignment, args.update_all
        )
        out = args.output / f"{path.stem}.png"
        image.save(out)
        if args.view_weights:
            out.with_suffix(".json").write_text(json.dumps(weights) + "\n")
        print(out, flush=True)


if __name__ == "__main__":
    main()
