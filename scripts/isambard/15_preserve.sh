#!/bin/bash
# Step 15: joint certificate of the rounded adapter and of its loss against the deployed adapter
# (src/preserve_certify.py). Uses step 14's select.json (no gradient pass): for each training-error
# cap tau, picks the rounding by predicted bound, certifies it with PAC-Bayes on S (delta/2), and
# bounds its disagreement with the deployed adapter on 2,000 fresh unlabelled pool prompts (delta/2).
#   0: r = 2, n = 4,000   1: r = 2, n = 8,000   2: r = 4, n = 4,000   3: r = 4, n = 8,000
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/15_preserve.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-preserve
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=01:00:00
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
[[ -f "$TD/select.json" ]] || { echo "No $TD/select.json: run step 14 first." >&2; exit 1; }
echo "path $RUN"
uv run python src/preserve_certify.py --traj_dir "$TD" --taus none,0.01,0.02,0.05 \
    --m 2000 --ms_report 500,1000 --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
