#!/usr/bin/env bash
# Launch Qwen4-35B-A3B all-linear W4A16/W8A16 on 3x RTX 3060 12 GB (PP=3, 14/14/12, MTP K=3).
# Requires: Avesed/Qwen4-35B-A3B-INT4-W4A16@884221765326a0002c6137dab4b945c0fe9fc539 downloaded to $SRC_MODEL.
set -euo pipefail

SRC_MODEL="${SRC_MODEL:-./models/Qwen4-35B-A3B-INT4-W4A16-88422176}"
DST_MODEL="${DST_MODEL:-./models/Qwen4-35B-A3B-W4A16-AllLin}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2,1}"
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-14,14,12}"
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_RUST_FRONTEND=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

exec python3 "$(dirname "$0")/serve_qwen4_alllin.py" \
  --src "$SRC_MODEL" \
  --dst "$DST_MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name qwen4-35b-a3b
