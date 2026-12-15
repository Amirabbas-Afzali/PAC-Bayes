#!/bin/bash
# Step 10: projection certificates where the complexity is affordable. Train LoRA-XS at n = 4,000
# and 8,000 for 6 epochs (Lamb's schedule), recording w (train_trajectory.py, only pi_ref, the
# initial and the final adapter evaluated), then project the final adapter onto top-k Fisher
# directions (three step shapes) or a random k-frame and certify each (project_certify.py).
#   0: LoRA-XS r = 4, n = 4,000    1: LoRA-XS r = 4, n = 8,000
#   2: LoRA-XS r = 2, n = 4,000    3: LoRA-XS r = 2, n = 8,000
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/10_large_n_projection.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-bign
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

source scripts/isambard/env.sh
case $SLURM_ARRAY_TASK_ID in
    0) R=4; N=4000 ;;
    1) R=4; N=8000 ;;
    2) R=2; N=4000 ;;
    3) R=2; N=8000 ;;
esac
echo "LoRA-XS r = $R, n = $N"
uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --n_train "$N" --train_epochs 6 --every 100 \
    --bits 4 --max_heldout 10000 --n_kl 512 --fisher_dir "$ROOT/fisher/loraxs_r${R}_s_1"
uv run python src/project_certify.py --traj_dir "$ROOT/trajectory/loraxs_r${R}_n_${N}_e6_s_1" \
    --epochs final --bits 4 --random_seeds 0 --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
