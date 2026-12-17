#!/bin/bash
# Scaled n-sweep, step 3 (Lamb et al.): his pipeline (train, quantise at 2/3/4 bits, certify with his
# code) on the same S as ours for each (adapter, n, seed), see scale_grid.sh. Independent of 23 and
# 24. His quantiser has no VeRA, so VeRA tasks exit at once. Skipped if the run already exists.
#   MODEL=... DATASET=... ADAPTERS="..." sbatch --array=0-<27 NA - 1> scripts/isambard/25_scale_lamb.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-sc-lamb
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh
source scripts/isambard/scale_grid.sh
grid_task "$SLURM_ARRAY_TASK_ID"
if [[ "$ATYPE" == vera ]]; then echo "VeRA: no Lamb et al. quantiser, skipped"; exit 0; fi
EXTRA=("${AARGS[@]}")
[[ "$ATYPE" == tiny_lora ]] && EXTRA+=(--global_scale)   # as his TinyLoRA runs
SUF=""; [[ $SS -gt 0 ]] && SUF="_ss$SS"
RUN="$ROOT/${TAG}_n_${N}${SUF}_s_${SEED}"
echo "Lamb $TAG, n = $N, seed $SEED (subsample seed $SS) -> $RUN"
if ls "$RUN"/quantized_b_4*/final_results.json >/dev/null 2>&1; then echo "exists"; exit 0; fi
uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$DATASET" \
    --adapter_type "$ATYPE" --rank "$R" "${EXTRA[@]}" --quant_bits 2,3,4 \
    --n_train "$N" --subsample_seed "$SS" --seed "$SEED" --learning_rate "$LR"
echo "Job finished at $(date)"
