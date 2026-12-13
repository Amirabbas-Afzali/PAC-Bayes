#!/bin/bash
# Step 1: zero-shot risk of Llama Guard 3 1B on Aegis 2.0 and BeaverTails (is fine-tuning needed?).
#   sbatch scripts/isambard/01_zero_shot.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-zeroshot
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh
for DS in "$AEGIS" "$BEAVERTAILS"; do
    uv run python src/eval_baseline.py --base_model "$MODEL" --dataset_name "$DS"
done
echo "Job finished at $(date)"
