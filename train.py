"""Train the LoRA weights on four-view groups."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from verbatim import VARIANTS
from verbatim.data import TrainingSet
from verbatim.losses import ImageLoss, training_loss
from verbatim.model import WEIGHTS, Network

ACCUMULATE = 2  # samples per update


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="folder with inputs/ and clean/")
    p.add_argument("--base", type=Path, required=True, help="Wan2.1-VACE-1.3B-diffusers folder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=VARIANTS, default="verbatim")
    p.add_argument("--init", type=Path, default=WEIGHTS / "pretrain.safetensors")
    p.add_argument("--updates", type=int, default=114)
    p.add_argument("--save-every", type=int, default=38)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=4242)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    net = Network(args.base, args.init, train=True)
    image_loss = ImageLoss().cuda()
    params = list(net.params.values())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    rng = torch.Generator().manual_seed(args.seed)
    stream = TrainingSet(args.data).stream(args.seed, aligned=args.variant != "joint_unaligned")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "log.jsonl").open("w", encoding="utf8") as log:
        for update in range(1, args.updates + 1):
            for _ in range(ACCUMULATE):
                loss, parts = training_loss(net, image_loss, *next(stream), rng, args.variant)
                (loss / ACCUMULATE).backward()
                log.write(json.dumps({"update": update, **parts}) + "\n")
                log.flush()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if update % args.save_every == 0 or update == args.updates:
                path = args.out / f"update{update:04d}.safetensors"
                save_file({n: v.detach().cpu().contiguous() for n, v in net.params.items()}, path)
                print(path, flush=True)


if __name__ == "__main__":
    main()
