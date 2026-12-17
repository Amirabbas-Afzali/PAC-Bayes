#!/bin/bash
# n-sweep, step 5: per-direction resolution (kappa in {0, 0.5, 1}: finer steps along directions that
# flip pi_ref's verdicts on the calibration prompts quickly, coarser elsewhere), r = 2 and 4.
# No retraining. Menu: 3 metric powers x 3 kappas x 33 resolutions (K = 297; kappa = 0 is v2).
#   select   select_certify.py --kappas 0,0.5,1 --flip_prompts cal        -> select_kappa.json
#   joint    preserve_certify.py --taus joint,0.05 (same 2,000 fresh prompts) -> preserve_kappa.json
# Pilot (seed 1 only, 18 tasks):
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch \
#     --array=0,3,9,12,18,21,27,30,36,39,45,48,54,57,63,66,72,75 scripts/isambard/20_sweep_kappa.sh
# All seeds (54 tasks): the same without --array.

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-kappa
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
echo "kappa menu: LoRA-XS r = $R, n = $N, seed $SEED -> $TD"
[[ -f "$TD/w.npz" ]] || { echo "No $TD/w.npz: run 17_sweep_ours.sh first." >&2; exit 1; }
if [[ ! -f "$TD/select_kappa.json" ]]; then
    uv run python src/select_certify.py --traj_dir "$TD" --exact_top 1 --grad_dtype float32 \
        --grad_batch_size 4 --save_grads 0 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --flip_prompts cal --kappas 0,0.5,1 --out_name select_kappa.json
fi
if [[ ! -f "$TD/preserve_kappa.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus joint,0.05 --m 2000 \
        --ms_report 500,1000 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --select_name select_kappa.json --out_name preserve_kappa.json
fi
echo "Job finished at $(date)"
