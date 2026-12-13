#!/bin/bash
# Step 1: zero-shot risk of Llama Guard 3 1B on Aegis 2.0 and BeaverTails (is fine-tuning needed?).
#   sbatch scripts/arc/01_zero_shot.sh
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --job-name=pb-zeroshot
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

source scripts/arc/env.sh
for DS in "$AEGIS" "$BEAVERTAILS"; do
    uv run python src/eval_baseline.py --base_model "$MODEL" --dataset_name "$DS"
done
