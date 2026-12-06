#!/usr/bin/env bash
# Generic test + metric script: runs prediction (bin/predict.py) and then metrics
# (bin/evaluate_predicts.py, SSIM/LPIPS/FID) in one pass.
#
# 两种用法（命令行参数优先于下面写入的值）：
#   1) 直接把路径写在下方 ===== 区域 ===== 内，然后直接运行  sh test.sh
#   2) sh test.sh <model_path> <indir> [outdir] [checkpoint] [gpu]

# ==================== 在这里写入你的路径 ====================
MODEL_PATH=                          # 例如 experiments/GDAformerS2-celeba
INDIR=                               # 例如 /path/to/test/images （含 *_mask*.png 掩码）
OUTDIR=                              # 留空默认 inference/<模型目录名>
CHECKPOINT=                          # 留空默认 last.ckpt
GPU=                                 # 留空默认 0
# ============================================================

MODEL_PATH=${1:-$MODEL_PATH}
INDIR=${2:-$INDIR}
OUTDIR=${3:-${OUTDIR:-inference/$(basename "$MODEL_PATH")}}
CHECKPOINT=${4:-${CHECKPOINT:-last.ckpt}}
GPU=${5:-${GPU:-0}}

# predict.py runs under hydra and changes the working directory,
# so resolve every path to an absolute one first.
abs_path() { case "$1" in /*) printf '%s' "$1";; *) printf '%s' "$(pwd)/$1";; esac; }
MODEL_PATH=$(abs_path "$MODEL_PATH")
INDIR=$(abs_path "$INDIR")
OUTDIR=$(abs_path "$OUTDIR")

MODEL_PATH=${MODEL_PATH:?请在脚本顶部写入 MODEL_PATH，或命令行传入: sh test.sh <model_path> <indir> [outdir] [checkpoint] [gpu]}
INDIR=${INDIR:?请在脚本顶部写入 INDIR，或命令行传入}

set -e

CUDA_VISIBLE_DEVICES=$GPU python3 bin/predict.py \
  model.path=$MODEL_PATH indir=$INDIR outdir=$OUTDIR model.checkpoint=$CHECKPOINT

python3 bin/evaluate_predicts.py \
  $(pwd)/configs/eval2_gpu.yaml $INDIR $OUTDIR ${OUTDIR}_metrics.csv
