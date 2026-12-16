#!/bin/bash
# n-sweep, step 2 (ours), one task per (r, n, seed), see sweep_grid.sh. Each step is skipped if
# its output exists, so a task can simply be resubmitted:
#   train   train_trajectory.py, 6 epochs (Lamb's schedule), reserve 4,000   -> w.npz
#   select  select_certify.py: one gradient pass, predicted pick, one exact pass -> select.json
#   joint   preserve_certify.py: tau in {0.01, 0.02, 0.05}, B + D with 2,000 fresh prompts
#           from the reserve                                                  -> preserve.json
# Output: $ROOT/sweep/loraxs_r<r>_n_<n>_e6_s_<seed>/
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/17_sweep_ours.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-ours
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-80

source scripts/isambard/env.sh
source scripts/isambard/sweep_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
FD="$ROOT/fisher/loraxs_r${R}_s_${SEED}"
TD="$ROOT/sweep/loraxs_r${R}_n_${N}_e6_s_${SEED}"
echo "LoRA-XS r = $R, n = $N, seed $SEED (subsample seed $SS) -> $TD"
[[ -f "$FD/fisher.npz" ]] || { echo "No Fisher at $FD: run 16_sweep_fisher.sh first." >&2; exit 1; }

if [[ ! -f "$TD/w.npz" || ! -f "$TD/trajectory.json" ]]; then
    uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$AEGIS" \
        --adapter_type lora_xs --rank "$R" --n_train "$N" --subsample_seed "$SS" --seed "$SEED" \
        --train_epochs 6 --every 100 --bits 4 --n_kl 512 --reserve "$RESERVE" --group sweep \
        --fisher_dir "$FD"
fi
if [[ ! -f "$TD/select.json" ]]; then
    uv run python src/select_certify.py --traj_dir "$TD" --exact_top 1 --grad_dtype float32 \
        --grad_batch_size 4 --save_grads 0 --max_heldout 2000 --n_kl 256 --batch_size 16
fi
if [[ ! -f "$TD/preserve.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus 0.01,0.02,0.05 \
        --m 2000 --ms_report 500,1000 --max_heldout 2000 --n_kl 256 --batch_size 16
fi
echo "Job finished at $(date)"
