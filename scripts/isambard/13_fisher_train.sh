#!/bin/bash
# Step 13: Fisher-aware fine-tuning. Train LoRA-XS inside the top-k eigenvectors of the calibration
# Fisher (projected gradient descent, src/train_trajectory.py --fisher_subspace k; 6 epochs, Lamb's
# schedule), then certify the final adapter with the improved behavioural code (step 12's --v2).
#   0: r = 2, n = 4,000, k = 64     1: r = 2, n = 4,000, k = 256
#   2: r = 2, n = 8,000, k = 64     3: r = 2, n = 8,000, k = 256
#   4: r = 4, n = 4,000, k = 128    5: r = 4, n = 4,000, k = 512
#   6: r = 4, n = 8,000, k = 128    7: r = 4, n = 8,000, k = 512
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/13_fisher_train.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-fstrain
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-7

source scripts/isambard/env.sh
R_LIST=(2 2 2 2 4 4 4 4)
N_LIST=(4000 4000 8000 8000 4000 4000 8000 8000)
K_LIST=(64 256 64 256 128 512 128 512)
R=${R_LIST[$SLURM_ARRAY_TASK_ID]}; N=${N_LIST[$SLURM_ARRAY_TASK_ID]}; K=${K_LIST[$SLURM_ARRAY_TASK_ID]}
echo "LoRA-XS r = $R, n = $N, trained in the top $K Fisher directions"
uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --n_train "$N" --train_epochs 6 --every 100 \
    --bits 4 --max_heldout 10000 --n_kl 512 --fisher_dir "$ROOT/fisher/loraxs_r${R}_s_1" \
    --fisher_subspace "$K"
uv run python src/white_certify.py --traj_dir "$ROOT/trajectory/loraxs_r${R}_n_${N}_e6_fs${K}_s_1" \
    --epochs final --v2 --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
