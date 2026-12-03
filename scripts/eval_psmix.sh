#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/eval_psmix.sh [DATASET] [MODEL] [MODEL_PATH] [SEVERITY] [GPU_ID]
# Example:
#   bash scripts/eval_psmix.sh modelnet pointnext cor_exp/modelnet40/pointnext_psmix/model_best_test.pth 5 0
#   bash scripts/eval_psmix.sh scanobjectnn dgcnn cor_exp/scanobjectnn_nobg/dgcnn_awd_psmix_0.01_hl/model_best_test.pth 5 0

DATASET="${1:-modelnet}"
MODEL="${2:-pointnext}"
MODEL_PATH="${3:-cor_exp/modelnet40/${MODEL}_psmix/model_best_test.pth}"
SEVERITY="${4:-5}"
GPU_ID="${5:-0}"

if [ "$DATASET" = "modelnet" ]; then
    CFG_DIR="modelnetc"
elif [ "$DATASET" = "scanobjectnn" ]; then
    CFG_DIR="scanobjectnnc"
elif [ "$DATASET" = "shapenet" ]; then
    CFG_DIR="shapenetc"
else
    echo "Unsupported dataset: $DATASET (choose from: modelnet, scanobjectnn, shapenet)"
    exit 1
fi

OUTPUT_PATH="./baseline/${CFG_DIR}/${MODEL}/${MODEL}_psmix_sev${SEVERITY}.txt"
mkdir -p "$(dirname "$OUTPUT_PATH")"

CORRUPTIONS=(
    uniform gaussian background impulse upsampling
    distortion_rbf distortion_rbf_inv density density_inc
    shear rotation cutout distortion occlusion lidar
)

for cor in "${CORRUPTIONS[@]}"; do
    echo "=== Evaluating PSMix | dataset=${DATASET} model=${MODEL} corruption=${cor} severity=${SEVERITY} ==="
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
        --entry test \
        --model-path "${MODEL_PATH}" \
        --exp-config "configs/${CFG_DIR}/corruption/${MODEL}.yaml" \
        --severity "${SEVERITY}" \
        --corruption "${cor}" \
        --output "${OUTPUT_PATH}"
done
