#!/bin/bash
# Step 5: risk of every subsampled run's quantised adapters on the 28,984 - n training-pool examples
# it never saw: an independent sample from the distribution the certificate is about (the Aegis test
# split is not). One array task per u in {1, 2, 4}, looping over n in {500, ..., 8000}. Runs on the
# full pool (n = 28,984) have nothing held out and are skipped.
#   sbatch scripts/isambard/05_heldout_aegis.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-heldout
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-2

source scripts/isambard/env.sh
US=(1 2 4)
U=${US[$SLURM_ARRAY_TASK_ID]}
for N in 500 1000 2000 4000 8000; do
    RUN=$ROOT/tinylora_u${U}_svdr4_tied_n_${N}_s_1
    DONE=( "$RUN"/quantized_b_*/final_results.json )
    if [ ! -e "${DONE[0]}" ]; then echo "skip u = $U, n = $N: no finished run"; continue; fi
    echo "=== u = $U, n = $N"
    uv run python src/eval_heldout.py --run_dir "$RUN" || echo "!!! held-out evaluation failed for $RUN"
done
echo "Job finished at $(date)"
