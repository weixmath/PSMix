#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/train_psmix.sh [DATASET] [CONFIG_NAME] [GPU_ID]
# Example:
#   bash scripts/train_psmix.sh modelnetc pointnext.yaml 0
#   bash scripts/train_psmix.sh scanobjectnnc dgcnn.yaml 0

DATASET="${1:-modelnetc}"
CONFIG="${2:-pointnext.yaml}"
GPU_ID="${3:-0}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python main_psmix.py \
    --exp-config "configs/${DATASET}/psmix/${CONFIG}"
