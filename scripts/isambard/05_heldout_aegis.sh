#!/bin/bash
# Step 5: risk of every subsampled run's quantised adapters (any adapter type) on the 28,984 - n
# training-pool examples it never saw: an independent sample from the distribution the certificate
# is about (the Aegis test split is not). Runs on the full pool have nothing held out and are
# skipped, as are runs already evaluated. The runs are shared out over the array tasks.
#   sbatch scripts/isambard/05_heldout_aegis.sh                 (or with MODEL=... in front)

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-heldout
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-2

source scripts/isambard/env.sh
TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
# First the list of runs that need it (fixed before any task writes results), then this task's share.
TODO=()
for RUN in $ROOT/*_n_*_s_1; do
    [ -d "$RUN" ] || continue
    DONE=( "$RUN"/quantized_b_*/final_results.json )
    [ -e "${DONE[0]}" ] || { echo "skip $RUN: unfinished"; continue; }
    grep -q '"n_train": [0-9]' "${DONE[0]}" || continue  # whole pool: nothing held out
    HELD=( "$RUN"/quantized_b_*/heldout_results.json )
    if [ -e "${HELD[0]}" ] && [ ${#HELD[@]} -eq ${#DONE[@]} ]; then continue; fi
    TODO+=( "$RUN" )
done
echo "${#TODO[@]} runs to evaluate, shared over $TASKS tasks"
for k in "${!TODO[@]}"; do
    [ $((k % TASKS)) -eq "${SLURM_ARRAY_TASK_ID:-0}" ] || continue
    echo "=== ${TODO[$k]}"
    uv run python src/eval_heldout.py --run_dir "${TODO[$k]}" || echo "!!! held-out evaluation failed for ${TODO[$k]}"
done
echo "Job finished at $(date)"
