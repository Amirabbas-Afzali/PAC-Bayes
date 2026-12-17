#!/bin/bash
# Scaled n-sweep, step 1: the reference Fisher of every (adapter, seed) frame, see scale_grid.sh.
# Small frames (u <= 16,384) store F; LoRA and VeRA store only the calibration gradients G (float32,
# a few GB each; never synced). Calibration prompts: Aegis' validation split, or BeaverTails' 2,000
# set-aside training rows. Skips frames that already have a Fisher.
#   MODEL=... DATASET=... ADAPTERS="..." sbatch --array=0-<3 NA - 1> scripts/isambard/23_scale_fisher.sh
# (submit_scale.sh sets the array size.)

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sc-fisher
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh
source scripts/isambard/scale_grid.sh
fisher_task "$SLURM_ARRAY_TASK_ID"
FD="$ROOT/fisher/${TAG}_s_${SEED}"
if [[ -f "$FD/fisher.npz" && -f "$FD/fisher_meta.json" ]]; then echo "exists: $FD"; exit 0; fi
echo "Fisher: $TAG, seed $SEED -> $FD"
uv run python src/compute_fisher.py --base_model "$MODEL" --dataset_name "$DATASET" \
    --adapter_type "$ATYPE" --rank "$R" "${AARGS[@]}" --seed "$SEED" \
    --dtype float32 --batch_size 1 --gradient_checkpointing
echo "Job finished at $(date)"
