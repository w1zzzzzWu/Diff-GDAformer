#!/usr/bin/env bash
# Generic Stage-II training (DM + PEN_S2 + GDAformer).
# Usage: sh train_S2.sh [celeba|place2] [batch_size_per_gpu]
#   celeba -> GDAformerS2-celeba  (batch 4)
#   place2 -> GDAformerS2-place2  (batch 4)
#
# NOTE: before running, convert the trained S1 checkpoint with S1forS2.py and set
# "generatorS2_path" / "generatorS1_path" in the corresponding GDAformerS2-*.yaml config.
set -e

DATASET=${1:-celeba}
BATCH=${2:-4}

case "$DATASET" in
  celeba) CONFIG="GDAformerS2-celeba"; LOCATION="";;
  place2) CONFIG="GDAformerS2-place2"; LOCATION="location=places_standard";;
  *) echo "usage: sh train_S2.sh [celeba|place2] [batch_size_per_gpu]"; exit 1;;
esac

export TORCH_HOME=$(pwd) && export PYTHONPATH=$(pwd)
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
  python3 bin/train.py -cn "$CONFIG" $LOCATION data.batch_size=$BATCH
