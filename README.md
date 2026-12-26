# Verbatim: Anchored Detail Transfer for Multi-View Image Restoration

[Project page](https://vanilaaaaaaaa.github.io/Verbatim/)

Verbatim restores a blurred photo with the help of three other views of the same scene. It projects each reference into the view of the target, keeps the references fixed while it generates the target, and learns in training which view to read at each place. The model is a LoRA on [Wan 2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers).

## Installation

Python 3.12 and an NVIDIA GPU with bfloat16 support.

```bash
git clone https://github.com/VANILAAAAAAAA/Verbatim.git
cd Verbatim
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
hf download Wan-AI/Wan2.1-VACE-1.3B-diffusers --include "transformer/*" --include "vae/*" --local-dir wan-base
```

`estimate_depth.py` and the `prepare_*.py` scripts run [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), which uses numpy 1, in an environment of its own. The examples already contain their depth.

```bash
python3.12 -m venv depth-env
depth-env/bin/pip install -r requirements-depth.txt --extra-index-url https://download.pytorch.org/whl/cu130
depth-env/bin/pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
```

The first run downloads the model DA3NESTED-GIANT-LARGE (6.8 GB).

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

Put the files in one folder, here `my_photos`, then add the depth and restore them:

```bash
depth-env/bin/python estimate_depth.py my_photos data/my_photos
python infer.py data/my_photos outputs/my_photos --base wan-base
```

The first command estimates the depth, scales it to your cameras and saves it as `Z` (4 x 512 x 512, in the units of `T`).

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
depth-env/bin/python prepare_groups.py train raw/Hypersim data/train
python train.py --data data/train --base wan-base --out runs/verbatim
```

These commands run the first stage, 114 updates on 76 groups. In the second stage, training continues once through the 5,760 groups of `splits/train_groups.csv`.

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
