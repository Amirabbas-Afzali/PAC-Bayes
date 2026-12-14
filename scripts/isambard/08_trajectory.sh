#!/bin/bash
# Step 8: the divergence path. Train one adapter for 30 epochs on a small S, record it after every
# epoch, and for each point measure the true KL to pi_ref, the error on S / held-out pool / test, and
# certificates under counting, isotropic and fixed-kappa divergence codes (src/train_trajectory.py).
# Needs the reference Fisher of each frame (steps 3 and 6). One array task per path:
#   0: LoRA-XS r = 4, n = 500     1: LoRA-XS r = 4, n = 1,000     2: LoRA-XS r = 2, n = 1,000
#   3: LoRA-GT u = 4, n = 500  (contrast: too small to overfit)
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/08_trajectory.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-traj
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

source scripts/isambard/env.sh
case $SLURM_ARRAY_TASK_ID in
    0) A=(--adapter_type lora_xs --rank 4 --n_train 500);   FD=loraxs_r4_s_1 ;;
    1) A=(--adapter_type lora_xs --rank 4 --n_train 1000);  FD=loraxs_r4_s_1 ;;
    2) A=(--adapter_type lora_xs --rank 2 --n_train 1000);  FD=loraxs_r2_s_1 ;;
    3) A=(--adapter_type tiny_lora --rank 4 --svd_rank 4 --weight_tying --n_train 500)
       FD=tinylora_u4_svdr4_tied_s_1 ;;
esac
echo "path ${A[*]}"
uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$AEGIS" "${A[@]}" \
    --train_epochs 30 --bits 4 --max_heldout 10000 --n_kl 512 \
    --fisher_dir "$ROOT/fisher/$FD"
echo "Job finished at $(date)"
