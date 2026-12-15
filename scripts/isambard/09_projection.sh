#!/bin/bash
# Step 9: code fewer coordinates. For the best-held-out and final epochs of each divergence path
# (step 8), project the adapter onto k directions fixed before seeing S, re-quantise and certify:
# top-k Fisher eigenvectors (Fisher-scaled or uniform steps) vs random k-frames (2 seeds), for
# k = 4, 8, ..., u (src/project_certify.py). Errors from the HF model (verdict log-odds sign).
#   0: LoRA-XS r = 4, n = 500     1: LoRA-XS r = 4, n = 1,000     2: LoRA-XS r = 2, n = 1,000
#   3: LoRA-GT u = 4, n = 500
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/09_projection.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-proj
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

source scripts/isambard/env.sh
case $SLURM_ARRAY_TASK_ID in
    0) RUN=loraxs_r4_n_500_e30_s_1 ;;
    1) RUN=loraxs_r4_n_1000_e30_s_1 ;;
    2) RUN=loraxs_r2_n_1000_e30_s_1 ;;
    3) RUN=tinylora_u4_svdr4_tied_n_500_e30_s_1 ;;
esac
TD="$ROOT/trajectory/$RUN"
if [[ ! -f "$TD/w.npz" ]]; then
    echo "No $TD/w.npz: run step 8 (08_trajectory.sh) with the same MODEL first." >&2
    exit 1
fi
echo "path $RUN"
uv run python src/project_certify.py --traj_dir "$TD" --epochs best,final \
    --bits 4 --random_seeds 0,1 --max_heldout 2000 --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
