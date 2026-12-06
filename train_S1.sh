#!/usr/bin/env bash
# Generic Stage-I training (PEN_S1 + GDAformer).
# Usage: sh train_S1.sh [celeba|place2] [batch_size_per_gpu]
#   celeba -> GDAformerS1-celeba  (batch 4)
#   place2 -> GDAformerS1-place2  (batch 4)
set -e

DATASET=${1:-celeba}
BATCH=${2:-4}

case "$DATASET" in
  celeba) CONFIG="GDAformerS1-celeba"; LOCATION="";;
  place2) CONFIG="GDAformerS1-place2"; LOCATION="location=places_standard";;
  *) echo "usage: sh train_S1.sh [celeba|place2] [batch_size_per_gpu]"; exit 1;;
esac

export TORCH_HOME=$(pwd) && export PYTHONPATH=$(pwd)
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
  python3 bin/train.py -cn "$CONFIG" $LOCATION data.batch_size=$BATCH
