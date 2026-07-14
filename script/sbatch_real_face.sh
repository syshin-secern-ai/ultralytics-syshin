#!/bin/bash

#SBATCH --job-name=ultralytics
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --cpus-per-task=224
#SBATCH --gpus=8
#SBATCH -o logs/%A.txt
#SBATCH --chdir=/purestorage/ailab/syshin/repository/ultralytics-syshin

unset RANK
unset LOCAL_RANK
unset WORLD_SIZE

set -euo pipefail

source .venv/bin/activate

# ultralytics 설정
export YOLO_CONFIG_DIR=${PWD}/.ultralytics
mkdir -p "${YOLO_CONFIG_DIR}"
export WANDB_API_KEY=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
yolo settings reset
yolo settings wandb=True

NAME=$(TZ=Asia/Seoul date +%y%m%d)_real_face
DATA=${DATA:-./config/datasets/20260417_real_face_detection_opensource.yaml}

if [ -d "runs/detect/${NAME}" ]; then
    echo "Error: runs/detect/${NAME} already exists. Aborting." >&2
    exit 1
fi

# Model scale -> (scale, mixup)
#   n: (0.5, 0.0)
#   s: (0.9, 0.05)
#   m: (0.9, 0.15)
#   l: (0.9, 0.15)
#   x: (0.9, 0.2)
yolo detect train \
    model=yolo11n.pt \
    data=${DATA} \
    epochs=100 \
    batch=128 \
    device="${CUDA_VISIBLE_DEVICES}" \
    name="${NAME}" \
    optimizer=SGD \
    lr0=0.005 \
    warmup_bias_lr=0.0

# wandb 로컬 로그 삭제 (이미 서버에 동기화됨)
rm -rf runs/detect/${NAME}/wandb

# RKNN exports run first in the isolated-rknn env: they regenerate best.onnx (opset 19),
# which would overwrite the plain ONNX export. Roll back to .venv when done.
source isolated-rknn/bin/activate

yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=rknn_raw \
    name=rk3588 \
    quantize=8 \
    fraction=1.0 \
    data=${DATA}

yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=rknn \
    name=rk3588 \
    quantize=16

source .venv/bin/activate

# INT8 calibration targets ~300 val images; set fraction to 300/<valset size> once known.
yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=onnx \
    quantize=8 \
    fraction=1.0 \
    data=${DATA} \
    device=cuda

yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=onnx \
    device=cuda

yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=openvino \
    quantize=8 \
    fraction=1.0 \
    data=${DATA}

yolo detect export \
    model=runs/detect/${NAME}/weights/best.pt \
    format=openvino

python val.py \
    --weights runs/detect/${NAME}/weights \
    --task detect \
    --data ${DATA}
