#!/bin/bash
# n-sweep, step 3 (Lamb et al.): his pipeline (train, quantise at 2/3/4 bits, certify with his
# code) on the same S as ours for each (r, n, seed), see sweep_grid.sh. Independent of 16 and 17.
# Skipped if the run already exists (seed 1 at n = 1k, 2k, 4k, 8k is already there).
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 sbatch scripts/isambard/18_sweep_lamb.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sw-lamb
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-80

source scripts/isambard/env.sh
source scripts/isambard/sweep_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
SUF=""; [[ $SS -gt 0 ]] && SUF="_ss$SS"
RUN="$ROOT/loraxs_r${R}_n_${N}${SUF}_s_${SEED}"
echo "Lamb LoRA-XS r = $R, n = $N, seed $SEED (subsample seed $SS) -> $RUN"
if ls "$RUN"/quantized_b_4*/final_results.json >/dev/null 2>&1; then echo "exists"; exit 0; fi
uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --quant_bits 2,3,4 \
    --n_train "$N" --subsample_seed "$SS" --seed "$SEED"
echo "Job finished at $(date)"
