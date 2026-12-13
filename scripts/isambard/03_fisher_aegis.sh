#!/bin/bash
# Step 3: the reference Fisher of $MODEL in each LoRA-GT frame (u in {1, 2, 4}), from the
# unlabelled Aegis 2.0 validation prompts (one prompt per backward, gradient checkpointing: Qwen3Guard
# runs eager attention, whose activations for a 6k-token prompt would not fit otherwise), with the real-scale checks: Phi(0) = 0, the Lemma 1 curve,
# split halves, the bfloat16 error, and the true KL of every trained adapter found under $ROOT.
# The Fisher does not depend on n, so one per u serves all runs. Submit after step 2 for the
# adapter check (submit_all.sh does this); without step 2 it still computes F and the other checks.
#   sbatch scripts/isambard/03_fisher_aegis.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-fisher
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-2

source scripts/isambard/env.sh
US=(1 2 4)
U=${US[$SLURM_ARRAY_TASK_ID]}

RUNS=$(ls -d $ROOT/tinylora_u${U}_svdr4_tied_n_*_s_1 2>/dev/null || true)
uv run python src/compute_fisher.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type tiny_lora --rank "$U" --svd_rank 4 --weight_tying --seed 1 \
    --dtype float32 --batch_size 1 --gradient_checkpointing --checks --n_check 64 \
    ${RUNS:+--adapter_runs $RUNS}
echo "Job finished at $(date)"
