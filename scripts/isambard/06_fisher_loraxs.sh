#!/bin/bash
# Step 6: the reference Fisher in LoRA-XS frames, to see whether its effective dimension grows with
# the adapter (LoRA-GT frames: about 2 directions out of 28-112). No training needed: the frame is
# rebuilt from the seed, as for run_pipeline.py. One array task per rank r in {2, 4}:
#   r = 2: u = 2^2 x 7 modules x layers;  r = 4: u = 4^2 x 7 x layers  (784 and 3,136 for Qwen3Guard-0.6B)
#   sbatch scripts/isambard/06_fisher_loraxs.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-fisher-xs
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-1

source scripts/isambard/env.sh
RS=(2 4)
R=${RS[$SLURM_ARRAY_TASK_ID]}

uv run python src/compute_fisher.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --seed 1 \
    --dtype float32 --batch_size 1 --gradient_checkpointing --checks --n_check 64
echo "Job finished at $(date)"
