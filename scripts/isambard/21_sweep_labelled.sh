#!/bin/bash
# n-sweep, step 6: the trained adapter's certificate with the labels of the disagreeing prompts only
# (r = 2 and 4; no gradient pass, no retraining). Reuses select_flips.json (step 19) and certifies
# the joint-optimised pick and the tau = 0.05 pick, as before, plus a bound on R(w) - R(w_hat) from
# the labels of (a) all disagreeing fresh prompts, (b) a random 100 of them, (c) a random 50
# (chosen from the unlabelled verdicts alone, before any label is read)      -> preserve_labelled.json
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/21_sweep_labelled.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-label
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0,1,2,3,4,5,9,10,11,12,13,14,18,19,20,21,22,23,27,28,29,30,31,32,36,37,38,39,40,41,45,46,47,48,49,50,54,55,56,57,58,59,63,64,65,66,67,68,72,73,74,75,76,77

source scripts/isambard/env.sh
source scripts/isambard/sweep_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
TD="$ROOT/sweep/loraxs_r${R}_n_${N}_e6_s_${SEED}"
echo "labelled disagreements: LoRA-XS r = $R, n = $N, seed $SEED -> $TD"
[[ -f "$TD/select_flips.json" ]] || { echo "No $TD/select_flips.json: run 19 first." >&2; exit 1; }
if [[ ! -f "$TD/preserve_labelled.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus joint,0.05 --m 2000 \
        --ms_report 500,1000 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --select_name select_flips.json --out_name preserve_labelled.json \
        --label_budgets all,100,50 --label_seed 0
fi
echo "Job finished at $(date)"
