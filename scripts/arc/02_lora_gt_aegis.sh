#!/bin/bash
# Step 2: train, quantise (2, 3, 4 bits) and certify LoRA-GT on Llama Guard 3 1B and Aegis 2.0 with
# Lamb et al.'s pipeline, one array task per u in {1, 2, 4} (r = 4, as in their paper), then the
# Brier bounds. This reproduces their numbers and gives the adapters we re-certify.
#   sbatch scripts/arc/02_lora_gt_aegis.sh
#SBATCH --clusters=htc
#SBATCH --partition=medium
#SBATCH --job-name=pb-loragt
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-2

source scripts/arc/env.sh
US=(1 2 4)
U=${US[$SLURM_ARRAY_TASK_ID]}

uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type tiny_lora --rank "$U" --svd_rank 4 --weight_tying --global_scale \
    --quant_bits 2,3,4

RUN=$(ls -d experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B/tinylora_u${U}_svdr4_tied_n_*_s_1)
uv run python src/run_brier_bounds.py --run_dir "$RUN"
