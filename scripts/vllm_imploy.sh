#!/bin/bash

# 指定使用的 GPU 卡号
export CUDA_VISIBLE_DEVICES=0

vllm serve /data/checkpoints/Qwen/Qwen3-VL-8B-Instruct \
    --served-model-name Qwen3-VL-8B-Instruct \
    --port 8001 \
    --trust-remote-code \
    --max-model-len 8192 \
    --limit-mm-per-prompt '{"image": 4}' \
    --gpu-memory-utilization 0.90