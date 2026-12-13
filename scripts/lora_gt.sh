#!/bin/bash
# Train, quantise and certify LoRA-GT (u = 2) on Llama Guard 3 1B and Egida at 2, 3 and 4 bits.
uv run python src/run_pipeline.py \
    --base_model meta-llama/Llama-Guard-3-1B --dataset_name HPAI-BSC/Egida \
    --adapter_type tiny_lora --rank 2 --svd_rank 4 --weight_tying --global_scale \
    --quant_bits 2,3,4
