#!/bin/bash
# VeRA learning-rate check before the sweep (Lamb's 1e-3 is for LoRA-style adapters): VeRA r = 256
# at n = 4,000, seed 1, learning rate 1e-3, 4e-3 or 1e-2 (task 0-2). Compare the trained adapter's
# held-out error in each trajectory.json (last row, heldout_risk), then submit the sweep with the best
# as VERA_LR. Output under $ROOT/lr_check/.
#   MODEL=... DATASET=... sbatch scripts/isambard/22_scale_lr_check.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sc-lr
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-2

source scripts/isambard/env.sh
source scripts/isambard/scale_grid.sh
LRS=(1e-3 4e-3 1e-2)
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
FD="$ROOT/fisher/vera_r256_s_1"
[[ -f "$FD/fisher.npz" ]] || { echo "No Fisher at $FD: run 23_scale_fisher.sh first." >&2; exit 1; }
uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$DATASET" \
    --adapter_type vera --rank 256 --n_train 4000 --subsample_seed 0 --seed 1 \
    --learning_rate "$LR" --train_epochs 6 --every 100 --bits 4 --n_kl 512 \
    --reserve "$RESERVE" --group "lr_check/lr_$LR" --fisher_dir "$FD"
echo "Job finished at $(date)"
