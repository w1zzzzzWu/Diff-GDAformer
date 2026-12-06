# Diff-GDAformer

Official code for **"Diff-GDAformer: A diffusion-guided dynamic attention transformer for image inpainting"**.

## Installation

```bash
# torch / torchvision: install manually to match your CUDA version
pip install -r requirements.txt

# optional: detectron2, only needed for segmentation-aware masks / evaluation
```

Before training, fill in the paths in `configs/training/location/*.yaml` and put the ADE20K
weights (`ade20k/ade20k-resnet50dilated-ppm_deepsup/encoder_epoch_20.pth`) under the project
root for the ResNetPL perceptual loss.

## Inference

### 1. Prepare the model directory

Inference requires a model directory with the following layout:

```
experiments/GDAformerS2-place2/
├── config.yaml          # full model config (must match the checkpoint architecture)
└── models/
    └── last.ckpt        # checkpoint (or any name, pass it as an argument)
```

> **Important**: each checkpoint must be used with its matching `config.yaml` — the model
> directories provided under `experiments/GDAformerS2-{celeba,place2}/` already contain the
> correct config for the corresponding checkpoint.

### 2. Run inference (with metrics)

```bash
# write your paths directly at the top of test.sh, or pass them as arguments:
sh test.sh <model_path> <indir> [outdir] [checkpoint] [gpu]

# example
sh test.sh experiments/GDAformerS2-place2 /path/to/test/images inference/place2_results last.ckpt 0
```

- `<indir>`: directory with test images and masks; mask files must contain `_mask` (e.g. `image_00001_mask.png`).
- `<outdir>`: default `inference/<model_name>`; results are saved as `<mask_name>.png`.
- After prediction, SSIM / LPIPS / FID are computed automatically and saved to `<outdir>_metrics.csv`.

### 3. Run inference only (without metrics)

```bash
export PYTHONPATH=$(pwd)
CUDA_VISIBLE_DEVICES=0 python3 bin/predict.py \
  model.path=<model_path> indir=<indir> outdir=<outdir> model.checkpoint=<ckpt>
```

## Pretrained models

| Dataset | Stage | Checkpoint | Link |
|---|---|---|---|
| Places | S2 | `places-S2-e107_2444.ckpt` | Coming soon |
| CelebA-HQ | S2 | `celeba-S2-e11.ckpt` | Coming soon |

Rename the downloaded file to `models/last.ckpt` and use the matching `config.yaml`
(ready-made configs are provided under `experiments/GDAformerS2-{celeba,place2}/config.yaml`).

## Prepare training and testing data

**CelebA-HQ**

Download `data256x256.zip` (30,000 images at 256x256) from
[Google Drive](https://drive.google.com/drive/folders/11Vz0fqHS2rXDb5pprgTjpD7S2BAJhi1P) and unzip it.

Split strategy: reindex the 30,000 images to `0.jpg ... 29999.jpg`, then randomly split them
into **28,000 training images** and **2,000 validation images**. Expected layout
(`data_root_dir` in `configs/training/location/celeba.yaml`):

```
<data_root_dir>/
├── train_256/   # 28,000 training images
└── val_256/     # 2,000 validation images (images + *_mask*.png masks)
```

Generate the validation masks (LaMa-style irregular masks):

```bash
sh fetch_data/celebahq_gen_masks.sh [source_dir] [outdir]
```

**Places**

Download Places365-Standard (`train_large_places365standard.tar`) from
http://places2.csail.mit.edu/download.html. Following the paper, select **8 scene categories
(40,000 images in total), resize them to 256x256** for training, and use the official test
images for evaluation. Expected layout (`configs/training/location/places_standard.yaml`):

```
<data_root_dir>/
├── train_256/      # 40,000 training images (8 categories, 256x256)
├── val_256/        # validation images (images + *_mask*.png masks)
└── evaluation/     # official test images for reporting paper metrics
```

Masks for Places can be generated with `bin/gen_mask_dataset.py` and the presets in `configs/data_gen/`.

## Training

The training follows two stages (see the paper):

**Stage I (PEN_S1 + GDAformer)**

```bash
# celeba: sh train_S1.sh celeba  |  place2: sh train_S1.sh place2
sh train_S1.sh [celeba|place2]
```

**Convert the Stage-I checkpoint**

```bash
# edit "path" and "save_path" in S1forS2.py (e.g. place-S1.pth), then:
python3 S1forS2.py
```

**Stage II (DM + PEN_S2 + GDAformer)**

```bash
# first set "generatorS2_path" and "generatorS1_path" in
# configs/training/GDAformerS2-{celeba,place2}.yaml to the converted .pth

sh train_S2.sh [celeba|place2]
```

**Note:** the scripts use one GPU (`CUDA_VISIBLE_DEVICES=0`) and batch size 4 by default;
adjust in the script and in `configs/training/trainer/*.yaml` (gpus / max_epochs) as needed.

## Evaluation

Metrics (SSIM / LPIPS / FID) can be computed from predictions at any time:

```bash
python3 bin/evaluate_predicts.py configs/eval2_gpu.yaml <datadir> <predictdir> <outpath.csv>
```

## Coming soon

- [ ] Download links for the pretrained models

## Acknowledgements

This code is built upon [LaMa](https://github.com/advimman/lama) and
[DiffIR](https://github.com/Zj-BinXia/DiffIR). Thanks for their great works.
