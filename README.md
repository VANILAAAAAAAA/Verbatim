# Verbatim: Anchored Detail Transfer for Multi-View Image Restoration

[Project page](https://vanilaaaaaaaa.github.io/Verbatim/)

Verbatim restores a blurred photo with the help of three other views of the same scene. It projects each reference into the view of the target, keeps the references fixed while it generates the target, and learns in training which view to read at each place. The model is a LoRA on [Wan 2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers).

## Installation

Python 3.12 and an NVIDIA GPU with bfloat16 support.

```bash
git clone https://github.com/VANILAAAAAAAA/Verbatim.git
cd Verbatim
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
hf download Wan-AI/Wan2.1-VACE-1.3B-diffusers --include "transformer/*" "vae/*" --local-dir wan-base
```

## Inference

```bash
python infer.py examples/inputs outputs --base wan-base
```

This restores the three examples. Our results are in `examples/outputs`, the clean photos in `examples/labels`.

To use your own photos, save four views, target first, in one NPZ file:

| Array | Shape | Content |
|---|---|---|
| `raw` | 4 x 3 x 512 x 512 | RGB, `uint8` |
| `K` | 4 x 3 x 3 | intrinsics, integer pixel centres |
| `T` | 4 x 4 x 4 | camera-to-world matrices, OpenCV axes |
| `Z` | 4 x 512 x 512 | depth, in the units of `T` |

The depth comes from [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), scaled to your cameras:

```python
import numpy as np
from verbatim import depth

model = depth.load_da3()
Z = depth.calibrate(raw, K, T, depth.estimate(model, raw, K, T))
np.savez_compressed("my_scene.npz", raw=raw, K=K, T=T, Z=Z)
```

## Configuration

| Setting | Value |
|---|---|
| Views | 1 target and 3 references, 512 x 512 |
| Sampling | 25 Euler steps from t = 1/2, empty prompt, seed 4242 |
| LoRA | rank 16, self-attention and feed-forward layers of the DiT and VACE blocks |
| Training | AdamW, learning rate 3e-5, weight decay 0.01, 2 samples per update |

`infer.py --variant` selects the weights: `verbatim` (default) or one of the ablations `no_view_loss`, `joint` and `joint_unaligned`.

## Training

```bash
python prepare_groups.py train raw/Hypersim data/train
python train.py --data data/train --base wan-base --out runs/verbatim
```

## Data and evaluation

[DATA.md](DATA.md) lists the data of every experiment, where to download it, and the evaluation commands.

## License

[Apache License 2.0](LICENSE). Wan 2.1, Depth Anything 3 and the data sets have their own licenses. The example photos are from [RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D) (MIT).

## Citation

```bibtex
@misc{chen2026verbatim,
  title  = {Verbatim: Anchored Detail Transfer for Multi-View Image Restoration},
  author = {Chen, Xisheng and Sha, Yetong and Cheng, Zhi-Qi},
  year   = {2026}
}
```
