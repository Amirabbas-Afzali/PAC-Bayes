#!/bin/bash
# n-sweep, step 4: choose the rounding to minimise the predicted JOINT certificate B + D (instead of a
# fixed tau), for r = 2 and 4 (task indices of sweep_grid.sh with r != 8). No retraining:
#   select   select_certify.py --flip_prompts cal: one gradient pass over S + one over the 1,394
#            unlabelled calibration prompts -> predicted training error and predicted verdict flips
#            of all 99 roundings                                            -> select_flips.json
#   joint    preserve_certify.py --taus joint: pick by predicted B(delta/2) + D(delta/2), then exact
#            B and D on the same 2,000 fresh prompts as before             -> preserve_joint.json
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/19_sweep_joint.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-joint
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0,1,2,3,4,5,9,10,11,12,13,14,18,19,20,21,22,23,27,28,29,30,31,32,36,37,38,39,40,41,45,46,47,48,49,50,54,55,56,57,58,59,63,64,65,66,67,68,72,73,74,75,76,77

source scripts/isambard/env.sh
source scripts/isambard/sweep_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
TD="$ROOT/sweep/loraxs_r${R}_n_${N}_e6_s_${SEED}"
echo "joint pick: LoRA-XS r = $R, n = $N, seed $SEED -> $TD"
[[ -f "$TD/w.npz" ]] || { echo "No $TD/w.npz: run 17_sweep_ours.sh first." >&2; exit 1; }
if [[ ! -f "$TD/select_flips.json" ]]; then
    uv run python src/select_certify.py --traj_dir "$TD" --exact_top 1 --grad_dtype float32 \
        --grad_batch_size 4 --save_grads 0 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --flip_prompts cal --out_name select_flips.json
fi
if [[ ! -f "$TD/preserve_joint.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus joint --m 2000 \
        --ms_report 500,1000 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --select_name select_flips.json --out_name preserve_joint.json
fi
echo "Job finished at $(date)"
