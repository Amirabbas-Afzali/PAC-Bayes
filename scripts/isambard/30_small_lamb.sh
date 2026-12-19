#!/bin/bash
# Lamb et al. on the same small-dataset grid as 29_small_ours.sh (his pipeline as in his paper: whole
# pool, quantise at 2/3/4 bits, his certificate). 48 tasks, same index order. Skipped if done.
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/30_small_lamb.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-small-lamb
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-47%30

DATASETS=(HPAI-BSC/Egida mmathys/openai-moderation-api-evaluation)
MODELS=(meta-llama/Llama-Guard-3-1B Qwen/Qwen3Guard-Gen-0.6B)
SPECS=("lora_xs 2 loraxs_r2" "lora_xs 4 loraxs_r4" "lora_xs 8 loraxs_r8"
       "tiny_lora 4 tinylora_u4_svdr4_tied")
i=$SLURM_ARRAY_TASK_ID
SEED=$(( i % 3 + 1 ))
read -r ATYPE R TAG <<< "${SPECS[$(( i / 3 % 4 ))]}"
export MODEL=${MODELS[$(( i / 12 % 2 ))]} DATASET=${DATASETS[$(( i / 24 ))]}
source scripts/isambard/env.sh
EXTRA=(); [[ "$ATYPE" == tiny_lora ]] && EXTRA=(--svd_rank 4 --weight_tying --global_scale)
if ls "$ROOT"/"${TAG}"_n_*_s_"${SEED}"/quantized_b_4*/final_results.json >/dev/null 2>&1; then
    echo "exists"; exit 0
fi
echo "Lamb $TAG, seed $SEED, $DATASET"
uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$DATASET" \
    --adapter_type "$ATYPE" --rank "$R" "${EXTRA[@]}" --quant_bits 2,3,4 --seed "$SEED" \
    --learning_rate 1e-3
echo "Job finished at $(date)"
