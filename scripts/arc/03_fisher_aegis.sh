#!/bin/bash
# Step 3: the reference Fisher of Llama Guard 3 1B in each LoRA-GT frame (u in {1, 2, 4}), from the
# unlabelled Aegis 2.0 validation prompts, with the real-scale checks (Phi(0) = 0, Lemma 1 curve,
# split halves, bfloat16 error and, if step 2 has finished, the true KL of each trained adapter).
# Does not need step 2 except for that last check.
#   sbatch scripts/arc/03_fisher_aegis.sh
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --job-name=pb-fisher
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-2

source scripts/arc/env.sh
US=(1 2 4)
U=${US[$SLURM_ARRAY_TASK_ID]}

RUNS=$(ls -d experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B/tinylora_u${U}_svdr4_tied_n_*_s_1 2>/dev/null || true)
uv run python src/compute_fisher.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type tiny_lora --rank "$U" --svd_rank 4 --weight_tying --seed 1 \
    --dtype float32 --batch_size 4 --checks --n_check 64 \
    ${RUNS:+--adapter_runs $RUNS}
