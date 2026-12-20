#!/bin/bash
# Lamb's two small datasets (Egida 792, OpenAI Moderation 1,344 pool examples) with BORROWED
# calibration prompts. Each run trains on the whole pool; held-out error and D's fresh unlabelled
# prompts come from the dataset's own test split (20% of the same random split, so the right
# distribution). The prior is certified twice, with the Fisher of the same model, adapter and seed
# computed from Aegis' and from BeaverTails' calibration prompts (no new Fisher). tau = 0.05.
# 48 tasks: {Egida, OpenAI Moderation} x {Llama Guard 3 1B, Qwen3Guard 0.6B} x
#           {LoRA-XS r = 2, 4, 8, TinyLoRA u = 4} x seeds 1-3.
#   -> $ROOT/small/<tag>_n_<pool>_e6_s_<seed>/{select,preserve}_cal_{aegis,beavertails}.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/29_small_ours.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-small
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=08:00:00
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
AARGS=(); [[ "$ATYPE" == tiny_lora ]] && AARGS=(--svd_rank 4 --weight_tying)
AEGIS_DS=nvidia/Aegis-AI-Content-Safety-Dataset-2.0
FD_A="experiments/Aegis-AI-Content-Safety-Dataset-2.0/${MODEL##*/}/fisher/${TAG}_s_${SEED}"
FD_B="experiments/BeaverTails/${MODEL##*/}/fisher/${TAG}_s_${SEED}"
for f in "$FD_A" "$FD_B"; do [[ -f "$f/fisher.npz" ]] || { echo "No Fisher at $f" >&2; exit 1; }; done

TD=$(ls -d "$ROOT"/small/"${TAG}"_n_*_e6_s_"${SEED}" 2>/dev/null | head -1 || true)  # none yet on a fresh run (set -e)
if [[ -z "$TD" || ! -f "$TD/w.npz" ]]; then
    uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$DATASET" \
        --adapter_type "$ATYPE" --rank "$R" "${AARGS[@]}" --n_train 0 --subsample_seed $(( SEED - 1 )) \
        --seed "$SEED" --learning_rate 1e-3 --train_epochs 6 --every 100 --bits 4 --n_kl 512 \
        --heldout_source test --cal_dataset "$AEGIS_DS" --group small --fisher_dir "$FD_A"
    TD=$(ls -d "$ROOT"/small/"${TAG}"_n_*_e6_s_"${SEED}" | head -1)
fi
echo "$TAG, seed $SEED -> $TD"
for pair in "aegis $FD_A" "beavertails $FD_B"; do
    read -r name FD <<< "$pair"
    if [[ ! -f "$TD/select_cal_$name.json" ]]; then
        uv run python src/select_certify.py --traj_dir "$TD" --fisher_dir "$FD" --exact_top 1 \
            --grad_dtype float32 --grad_batch_size 4 --max_heldout 2000 --n_kl 256 --batch_size 16 \
            --out_name "select_cal_$name.json"
    fi
    if [[ ! -f "$TD/preserve_cal_$name.json" ]]; then
        uv run python src/preserve_certify.py --traj_dir "$TD" --taus 0.05 --m 100000 \
            --ms_report 100 --max_heldout 2000 --n_kl 256 --batch_size 16 \
            --select_name "select_cal_$name.json" --out_name "preserve_cal_$name.json"
    fi
done
echo "Job finished at $(date)"
