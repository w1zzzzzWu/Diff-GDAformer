#!/usr/bin/env bash
# Generate LaMa-style irregular masks for CelebA-HQ validation images.
# Usage: sh fetch_data/celebahq_gen_masks.sh [source_dir] [outdir]
#   source_dir : dir with clean images   (default: <data_root>/val_source_256)
#   outdir     : output images + *_mask*.png masks (default: <data_root>/val_256/random_thick_256)
#
# Other mask presets: configs/data_gen/random_{thin,medium}_{256,512}.yaml
set -e

SOURCE=${1:-val_source_256}
OUTDIR=${2:-val_256/random_thick_256}

python3 bin/gen_mask_dataset.py \
  $(pwd)/configs/data_gen/random_thick_256.yaml \
  "$SOURCE" \
  "$OUTDIR"
