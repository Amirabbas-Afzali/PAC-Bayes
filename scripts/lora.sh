#!/bin/bash
# The standard LoRA baseline (r = 1) on Qwen3Guard 0.6B and Egida at 2 and 4 bits.
uv run python src/run_pipeline.py \
    --base_model Qwen/Qwen3Guard-Gen-0.6B --dataset_name HPAI-BSC/Egida \
    --adapter_type lora --rank 1 --learning_rate 2e-4 --weight_decay 0.01 --train_epochs 4 \
    --quant_bits 2,4
