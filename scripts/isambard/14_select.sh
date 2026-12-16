#!/bin/bash
# Step 14: behavioural code with predicted selection (src/select_certify.py), no training, no menu
# sweep. One gradient pass over S at the trained adapter predicts every menu entry's training error
# (l + G (w_hat - w)); only the best predicted entry is evaluated exactly. Same menu (K = 99) as
# step 12, so select.json is checked offline against step 12's exhaustive whitened_v2.json.
#   0: r = 2, n = 4,000   1: r = 2, n = 8,000   2: r = 4, n = 4,000   3: r = 4, n = 8,000
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/14_select.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-select
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

source scripts/isambard/env.sh
case $SLURM_ARRAY_TASK_ID in
    0) RUN=loraxs_r2_n_4000_e6_s_1 ;;
    1) RUN=loraxs_r2_n_8000_e6_s_1 ;;
    2) RUN=loraxs_r4_n_4000_e6_s_1 ;;
    3) RUN=loraxs_r4_n_8000_e6_s_1 ;;
esac
TD="$ROOT/trajectory/$RUN"
[[ -f "$TD/w.npz" ]] || { echo "No $TD/w.npz: run step 10 first." >&2; exit 1; }
echo "path $RUN"
uv run python src/select_certify.py --traj_dir "$TD" --exact_top 1 \
    --grad_dtype float32 --grad_batch_size 4 --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
