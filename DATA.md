# Data

Every experiment of the paper is listed in `splits/` with the original file names of the data sets. This repository holds three RealX3D examples. Please download the data from the official sources below.

## Sources

| Data set | Used for | Download | Terms |
|---|---|---|---|
| RealX3D | tests with real defocus | [ToferFish/RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D): `data_4/data4_defocus_strong.tar.gz`, `data_4/data4_dynamic.tar.gz` | MIT |
| ETH3D | tests with motion blur | [eth3d.net](https://www.eth3d.net/datasets): `multi_view_training_dslr_undistorted.7z` | see the website |
| Hypersim | training, tests with motion blur | [apple/ml-hypersim](https://github.com/apple/ml-hypersim): `scene_cam_XX_final_hdf5/frame.XXXX.color.hdf5` of the listed scenes | CC BY-SA 3.0 |
| ScanNet++ | tests with motion blur | access from [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/), then `scannetpp.zip` of [DA3-BENCH](https://huggingface.co/datasets/depth-anything/DA3-BENCH) for the clean iPhone frames and `scannetpp/` of [GARD-eval-bench](https://huggingface.co/datasets/jinlovespho/GARD-eval-bench) for the blurred ones | ScanNet++ Terms of Use |
| STRinGS-360 | text restoration | [strings-official/STRinGS](https://github.com/strings-official/STRinGS) | see the project page |

## Experiments

| Experiment | Data | Index |
|---|---|---|
| Image restoration, real defocus | 192 targets in 8 RealX3D scenes | `realx3d.csv`, `realx3d_cameras.csv` |
| Image restoration, motion blur | 130 ETH3D, 295 Hypersim and 500 ScanNet++ groups in 13, 30 and 20 scenes | `motion.csv`, `views.csv`, `kernels.npz` |
| Reference quality | the same targets with blurred and with clear references | setting `blurred` / `clear` |
| What each metric rewards | the clean targets of image restoration | `realx3d.csv`, `motion.csv` |
| Local regions and local contours | two regions on each of 186 RealX3D, 162 Hypersim and 31 ETH3D targets | `regions.csv` |
| Distractor regions | 369 regions on 186 RealX3D targets | `distractors.csv` |
| Text restoration | 175 windows with 1,514 words in 5 captures | `text.csv`, `text_words.csv`, `kernels.npz` |
| Two-view reconstruction | 192 RealX3D and 274 Hypersim targets | `reconstruction.csv` |
| Stereo depth, held-out fifth view | the same 192 RealX3D targets | `reconstruction.csv` |
| Ablation | the same 192 RealX3D targets with blurred references and with one clear reference | settings `blurred` / `one_clear` of `realx3d.csv` |
| Initial training | 20,328 Hypersim groups in 305 scenes | `train_initial.csv` |
| Target-only training | 76 Hypersim groups three times, then 5,760 groups once | `train.csv`, `train_groups.csv` |

No test scene of Hypersim is used in training.

## Files

**`realx3d.csv`** lists each target three times, once per setting. `blurred` uses the `defocus_strong` capture of every view, `one_clear` replaces the first reference with its `dynamic` capture, and `clear` replaces all three. Paths are relative to the extracted archives. The clean target is the file of the same name in `val/`. `realx3d_cameras.csv` gives the COLMAP cameras of the release.

**`motion.csv`** lists the target, its three references and the seed of each group. ETH3D and Hypersim views refer to `views.csv`, and ScanNet++ views are paths below `scannetpp/`. Scores are averaged over the groups of a target, the targets of a `camera`, the cameras of a scene and the scenes.

**`views.csv`** gives the official file of each 512 × 512 view, its square crop (`x`, `y`, `side`), the scale of Hypersim's official tone mapping, the intrinsics `k00`–`k22` after the crop and the camera-to-world matrix `t00`–`t23`. The names of Hypersim training views contain the crop: in `ai_001_006_cam00_f0097_t1`, `t1` is the left and `t2` the right square of frame 97 of `cam_00`, vertically centred. The squares have 512 pixels, except in these scenes:

| Side | Scenes |
|---|---|
| 513 | ai_027_010, ai_028_001, ai_039_008, ai_043_005 |
| 514 | ai_050_003, ai_052_002 |
| 515 | ai_030_010, ai_042_005 |
| 516 | ai_039_009 |
| 522 | ai_041_008 |
| 525 | ai_019_007 |
| 529 | ai_047_001 |

**`kernels.npz`** holds one blur kernel per view of `motion.csv` (ETH3D and Hypersim), per window of `text.csv` and per motion-blurred target of `train.csv`. `blur` in `prepare_groups.py` applies it.

**`regions.csv`** gives the upper left corner (`x`, `y`) of each 96 × 96 region in the target. `visible` is the reference that sees the region and `hidden` the one that does not. All other references are blurred. The contour test uses the same RealX3D targets and reference pairs.

**`distractors.csv`** gives 96 × 96 regions in the same way. The clear capture of the reference `distractor` contains the distractor, and that of `other` sees the surface.

**`text.csv`** lists the photographs of the target and of its references, and the upper left corner of the 512 × 512 window in each (`x0`, `y0` for the target, `x1`–`y3` for the references). The windows are cut at native resolution from photographs of about 1,500 × 1,000 pixels. **`text_words.csv`** gives each word, its corners in the target window and the number of references in which it can be read.

**`reconstruction.csv`** gives the clean held-out view of each target. No method receives it.

**`train_initial.csv`** lists the four views of each group. **`train_groups.csv`** lists the groups in training order with the target first, the type of blur, the number of blurred views (1: target, 3: target and two references, 4: all views), the number of image rows and the noise level in gray levels. **`train.csv`** lists the 76 groups of the first stage with the blur of the target, where `sigma` is the Gaussian blur of the target and of blurred references. The cameras of the training views come from Hypersim's camera trajectories and `metadata_camera_parameters.csv`.

## Preparation

`prepare_groups.py` cuts the views, applies the blur and writes the cameras. The `prepare_*.py` scripts run in `depth-env`, see Installation in the [README](README.md).

```bash
depth-env/bin/python prepare_groups.py ETH3D raw/ETH3D data/ETH3D
depth-env/bin/python prepare_groups.py Hypersim raw/Hypersim data/Hypersim
depth-env/bin/python prepare_groups.py ScanNet++_iPhone raw/DA3-BENCH/scannetpp data/ScanNet++_iPhone \
    --blurred raw/GARD-eval-bench/scannetpp
depth-env/bin/python prepare_groups.py train raw/Hypersim data/train
```

Each path is the folder that holds the scene folders. RealX3D needs no such step: `prepare_realx3d.py` reads the extracted archives.

## Evaluation

Each data set has its own folder in `raw/` (download), `data/` (inputs), `outputs/` (restored images) and `scores/`.

**RealX3D**, 192 targets with real defocus. The references are all blurred (`blurred`), clear in one view (`one_clear`) or all clear (`clear`).

```bash
hf download ToferFish/RealX3D data_4/data4_defocus_strong.tar.gz data_4/data4_dynamic.tar.gz \
    --repo-type dataset --local-dir raw/RealX3D
for f in raw/RealX3D/data_4/*.tar.gz; do tar -xzf "$f" -C raw/RealX3D; done

depth-env/bin/python prepare_realx3d.py raw/RealX3D data/RealX3D/inputs
python infer.py data/RealX3D/inputs outputs/RealX3D --base wan-base --view-weights
python evaluate_realx3d.py outputs/RealX3D raw/RealX3D scores/RealX3D --view-weights
```

`--view-weights` also reports how much the target reads from each view. To try a single target first, add `--target Chocolate_0001` to the first and the last command. With `--switch` in both, one reference at a time is clear; give this run its own folders, for example `RealX3D_switch`.

**ETH3D, Hypersim and ScanNet++**, 925 targets with motion blur, with blurred and with clear references. `raw/ETH3D` holds the ETH3D scenes.

```bash
depth-env/bin/python prepare_groups.py ETH3D raw/ETH3D data/ETH3D
depth-env/bin/python prepare_motion.py ETH3D data/ETH3D/groups data/ETH3D/inputs
python infer.py data/ETH3D/inputs outputs/ETH3D --base wan-base
python evaluate_motion.py ETH3D outputs/ETH3D data/ETH3D/labels scores/ETH3D
```

For the other two, write `Hypersim` or `ScanNet++_iPhone` in place of `ETH3D`. The first command of each is given under Preparation.

**Ablation**, on the RealX3D inputs from above. The three variants repeat the last 1,920 training updates of `verbatim` from the same checkpoint, with the same samples in the same order.

```bash
for v in no_view_loss joint joint_unaligned; do
    python infer.py data/RealX3D/inputs outputs/RealX3D_$v --base wan-base --variant $v --view-weights
    python evaluate_realx3d.py outputs/RealX3D_$v raw/RealX3D scores/RealX3D_$v --view-weights
done
```

Two options of `infer.py` change the final model at test time. `--no-alignment` does not reproject the references, and `--update-all` updates all four views in sampling.

## Examples in the figures

| Figure | Targets |
|---|---|
| First page | ai_048_008_4946eaea |
| Framework overview | GearWorks_0009 |
| Sampling and local view selection | (a) books_00072_0, (b) GearWorks_0009 |
| Qualitative results | courtyard_02f166eb, facade_35c0c622, ai_031_008_94ce8d48, ai_053_010_2c38980a, 40aec5fffa_16, 7831862f02_19, Popcorn_0009, GearWorks_0017 |
| Text evaluation (b) | books_00006_0, books_00070_0, shelf_00014_0, shelf_00034_0, shelf_00046_0, chemicals_00033_0, chemicals_00041_0, extinguisher_00002_0, extinguisher_00099_0, globe_00122_0, globe_00189_0, globe_00193_0 |
| Visibility protocol and local regions | (a) Ujikintoki_0006, (b) Chocolate_0008, Limon_0015, Popcorn_0011 |
| Local contours and distractor regions | MilkCookie_0003, Ujikintoki_0006 |
| 3D error of the restored targets | Chocolate_0005, Cupcake_0021, Ujikintoki_0022 |
| Two-view reconstruction | ai_033_002_9117d2d5, ai_035_001_10ec40eb, ai_023_005_cf45259f, ai_039_002_5d118213, ai_031_008_292a2ac1, Ujikintoki_0008 |
| Qualitative ablation | Laboratory_0005, Limon_0003 |
| Test and training inputs | test: courtyard_0ce818a8, Limon_0019; training: ai_029_005_c4fef8cf |
| Text with all baselines | books_00074_0, chemicals_00037_0, extinguisher_00102_0, globe_00121_0, shelf_00020_0 |
| Text restoration on nine words | books_00013_0, books_00067_0, shelf_00050_0, chemicals_00024_0, globe_00120_0, globe_00138_0, globe_00161_0 |
| Switching the clear reference, static scenes | relief_547f46b4, ai_031_008_068f2388, ai_035_001_2b76088b |
| Switching the clear reference, RealX3D | Cupcake_0018, GearWorks_0016, Laboratory_0012, MilkCookie_0007, Ujikintoki_0013 |
| Whole images | delivery_area_fbeecaa9, facade_bb20235d, relief_2_179067e2, terrace_a66dce57, ai_031_008_292a2ac1, ai_033_002_ff3b4bb9, ai_051_001_e3b3111f, ai_052_009_5fff7568, 09c1414f1b_10, 9071e139d9_04, c5439f4607_22, cc5237fd77_18, Chocolate_0011, Cupcake_0019, Limon_0019, Popcorn_0023 |
| More qualitative results | electro_2971cfc4, facade_bb20235d, ai_028_005_c6325d20, ai_051_001_e3b3111f, 09c1414f1b_10, 9071e139d9_04, Chocolate_0011, Cupcake_0019 |
| Held-out fifth view | Cupcake_0029, Limon_0004 |
| Objects present only in the reference | GearWorks_0004, Popcorn_0006, Popcorn_0010, Ujikintoki_0002, Ujikintoki_0006, Ujikintoki_0026 |
| 3D error on further examples | Chocolate_0009, GearWorks_0001, MilkCookie_0010, Popcorn_0010, Ujikintoki_0024 |
| Cross-sections of the reconstructions | Chocolate_0005, MilkCookie_0010, Popcorn_0010, Ujikintoki_0022 |
| Local stereo depth | Chocolate_0013, Popcorn_0021, Ujikintoki_0002 |
| Further local view selection | Laboratory_0006, Limon_0014, MilkCookie_0009, Ujikintoki_0002 |
