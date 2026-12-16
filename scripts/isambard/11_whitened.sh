#!/bin/bash
# Step 11: code the behavioural change, not the weights. For the final adapters of step 10 (LoRA-XS,
# n = 4,000 / 8,000), describe w in Fisher-whitened coordinates (length = local KL to pi_ref),
# rounded to a behavioural resolution s, keeping the top-k directions; certify each (k, s) of the
# menu (src/white_certify.py). Reuses step 10's saved weights: no training.
#   0: r = 2, n = 4,000   1: r = 2, n = 8,000   2: r = 4, n = 4,000   3: r = 4, n = 8,000
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/11_whitened.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-white
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=02:00:00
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
if [[ ! -f "$TD/w.npz" ]]; then
    echo "No $TD/w.npz: run step 10 (10_large_n_projection.sh) with the same MODEL first." >&2
    exit 1
fi
echo "path $RUN"
uv run python src/white_certify.py --traj_dir "$TD" --epochs final \
    --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
