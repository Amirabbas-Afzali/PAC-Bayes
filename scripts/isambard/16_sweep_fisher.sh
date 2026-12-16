#!/bin/bash
# n-sweep, step 1: the reference Fisher for every LoRA-XS frame in the sweep, r in {2, 4, 8} x
# seed in {1, 2, 3} (the frame is rebuilt from the seed). Skips frames that already have one.
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/16_sweep_fisher.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-fisher
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-8

source scripts/isambard/env.sh
source scripts/isambard/sweep_grid.sh
SEED=${SEEDS[$(( SLURM_ARRAY_TASK_ID % 3 ))]}
R=${RS[$(( SLURM_ARRAY_TASK_ID / 3 ))]}
FD="$ROOT/fisher/loraxs_r${R}_s_${SEED}"
if [[ -f "$FD/fisher.npz" ]]; then echo "exists: $FD"; exit 0; fi
echo "Fisher: LoRA-XS r = $R, seed $SEED"
uv run python src/compute_fisher.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --seed "$SEED" \
    --dtype float32 --batch_size 1 --gradient_checkpointing
echo "Job finished at $(date)"
