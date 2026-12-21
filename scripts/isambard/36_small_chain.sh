#!/bin/bash
# Chain-rule certificates for LoRA r = 1 and VeRA r = 256 on Lamb's two small datasets (Egida 792,
# OpenAI Moderation 1,344 pool examples), with BORROWED calibration prompts, as in job 29: each run
# trains on the whole pool; held-out error and D's fresh prompts come from the dataset's test split.
# Certified twice, with the Fisher (same model, adapter, seed) from Aegis' and from BeaverTails'
# calibration prompts; every later stage uses that Fisher's prompts. Two-stage and three-stage codes,
# every frontier point evaluated. Llama Guard 3 1B, seed 1. 4 tasks: {Egida, OpenAI Mod} x {LoRA, VeRA}.
#   -> $ROOT/small/<tag>_n_<pool>_e6_s_1/{chain_certify,chain3_certify}_cal_{aegis,beavertails}.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/36_small_chain.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-smallchain
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

DATASETS=(HPAI-BSC/Egida mmathys/openai-moderation-api-evaluation)
SPECS=("lora 1 lora_r1 1e-3" "vera 256 vera_r256 4e-3")
i=$SLURM_ARRAY_TASK_ID
SEED=1
read -r ATYPE R TAG LR <<< "${SPECS[$(( i % 2 ))]}"
export MODEL=meta-llama/Llama-Guard-3-1B DATASET=${DATASETS[$(( i / 2 ))]}
source scripts/isambard/env.sh
AEGIS_DS=nvidia/Aegis-AI-Content-Safety-Dataset-2.0
FD_A="experiments/Aegis-AI-Content-Safety-Dataset-2.0/${MODEL##*/}/fisher/${TAG}_s_${SEED}"
FD_B="experiments/BeaverTails/${MODEL##*/}/fisher/${TAG}_s_${SEED}"
for f in "$FD_A" "$FD_B"; do [[ -f "$f/fisher.npz" ]] || { echo "No Fisher at $f" >&2; exit 1; }; done

TD=$(ls -d "$ROOT"/small/"${TAG}"_n_*_e6_s_"${SEED}" 2>/dev/null | head -1 || true)
if [[ -z "$TD" || ! -f "$TD/w.npz" ]]; then
    uv run python src/train_trajectory.py --base_model "$MODEL" --dataset_name "$DATASET" \
        --adapter_type "$ATYPE" --rank "$R" --n_train 0 --subsample_seed $(( SEED - 1 )) \
        --seed "$SEED" --learning_rate "$LR" --train_epochs 6 --every 100 --bits 4 --n_kl 512 \
        --heldout_source test --cal_dataset "$AEGIS_DS" --group small --fisher_dir "$FD_A"
    TD=$(ls -d "$ROOT"/small/"${TAG}"_n_*_e6_s_"${SEED}" | head -1)
fi
echo "$TAG -> $TD"
COMMON=(--taus 0.05,0.1,0.12,0.15,0.17,0.2,0.3 --m 100000 --ms_report 100 --max_heldout 2000
        --batch_size 16 --eval_frontier)
for pair in "aegis $FD_A" "beavertails $FD_B"; do
    read -r name FD <<< "$pair"
    [[ -f "$TD/chain_certify_cal_$name.json" ]] || uv run python src/chain_certify.py --traj_dir "$TD" \
        --fisher_dir "$FD" "${COMMON[@]}" --out_name "chain_certify_cal_$name.json"
    [[ -f "$TD/chain3_certify_cal_$name.json" ]] || uv run python src/chain3_certify.py --traj_dir "$TD" \
        --fisher_dir "$FD" "${COMMON[@]}" --out_name "chain3_certify_cal_$name.json"
done
echo "Job finished at $(date)"
