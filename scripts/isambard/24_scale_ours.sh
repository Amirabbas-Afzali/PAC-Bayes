#!/bin/bash
# Scaled n-sweep, step 2 (ours), one task per (adapter, n, seed), see scale_grid.sh. Each step is
# skipped if its output exists, so a task can simply be resubmitted:
#   train   train_trajectory.py, 6 epochs (Lamb's schedule), reserve 4,000      -> w.npz
#   select  select_certify.py with the damped menu (3 metric powers x 5 dampings x 33 resolutions,
#           K = 495): one gradient pass projected on the menu, predicted pick, one exact pass
#                                                                               -> select_damped.json
#   certify preserve_certify.py, tau = 0.05: bound B (delta/2) of the rounded adapter and its certified
#           loss D (delta/2) on 2,000 fresh unlabelled prompts, also reported on 500 and 1,000
#                                                                               -> preserve_damped.json
# Output: $ROOT/sweep/<adapter tag>_n_<n>_e6_s_<seed>/ (for Llama Guard on Aegis the LoRA-XS runs
# already trained there are reused: only select and certify run).
#   MODEL=... DATASET=... ADAPTERS="..." sbatch --array=0-<27 NA - 1> scripts/isambard/24_scale_ours.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sc-ours
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh
source scripts/isambard/scale_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
FD="$ROOT/fisher/${TAG}_s_${SEED}"
TD="$ROOT/sweep/${TAG}_n_${N}_e6_s_${SEED}"
echo "$TAG, n = $N, seed $SEED (subsample seed $SS), lr $LR -> $TD"
[[ -f "$FD/fisher.npz" ]] || { echo "No Fisher at $FD: run 23_scale_fisher.sh first." >&2; exit 1; }

if [[ ! -f "$TD/w.npz" || ! -f "$TD/trajectory.json" ]]; then
    uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$DATASET" \
        --adapter_type "$ATYPE" --rank "$R" "${AARGS[@]}" --n_train "$N" --subsample_seed "$SS" \
        --seed "$SEED" --learning_rate "$LR" --train_epochs 6 --every 100 --bits 4 --n_kl 512 \
        --reserve "$RESERVE" --group sweep --fisher_dir "$FD"
fi
if [[ ! -f "$TD/select_damped.json" ]]; then
    uv run python src/select_certify.py --traj_dir "$TD" --exact_top 1 --grad_dtype float32 \
        --grad_batch_size 4 --grad_max_tokens "${GRAD_MAX_TOKENS:-4096}" \
        --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --out_name select_damped.json
fi
if [[ ! -f "$TD/preserve_damped.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus 0.05 --m 2000 --ms_report 500,1000 \
        --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --select_name select_damped.json --out_name preserve_damped.json
fi
echo "Job finished at $(date)"
