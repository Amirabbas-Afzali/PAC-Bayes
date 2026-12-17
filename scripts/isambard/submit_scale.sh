#!/bin/bash
# Queue the scaled n-sweep for one (model, dataset) from the repo root on a login node:
#   MODEL=Qwen/Qwen3Guard-Gen-0.6B DATASET=nvidia/Aegis-AI-Content-Safety-Dataset-2.0 \
#       HF_HUB_OFFLINE=1 bash scripts/isambard/submit_scale.sh
# 23 Fisher (3 NA tasks) -> 24 ours (27 NA tasks, after 23); 25 Lamb (27 NA tasks) alongside.
# ADAPTERS="loraxs:8 vera:256" restricts the adapters (default: all six in scale_grid.sh);
# VERA_LR sets VeRA's learning rate; THROTTLE=20 limits how many tasks of each array run at once.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard
T=""; [[ -n "${THROTTLE:-}" ]] && T="%$THROTTLE"
export MODEL="${MODEL:-meta-llama/Llama-Guard-3-1B}"
export DATASET="${DATASET:-nvidia/Aegis-AI-Content-Safety-Dataset-2.0}"
export ADAPTERS="${ADAPTERS:-loraxs:2 loraxs:4 loraxs:8 tinylora:4 vera:256 lora:1}"
export VERA_LR="${VERA_LR:-4e-3}"
read -r -a A <<< "$ADAPTERS"
NA=${#A[@]}
fisher=$(sbatch --parsable --array=0-$(( 3 * NA - 1 ))$T $S/23_scale_fisher.sh)
ours=$(sbatch --parsable --array=0-$(( 27 * NA - 1 ))$T --dependency=afterany:$fisher $S/24_scale_ours.sh)
lamb=$(sbatch --parsable --array=0-$(( 27 * NA - 1 ))$T $S/25_scale_lamb.sh)
echo "model $MODEL | dataset $DATASET | adapters: $ADAPTERS (VeRA lr $VERA_LR)"
echo "Fisher $fisher ($(( 3 * NA ))) | ours $ours ($(( 27 * NA )), after Fisher) | Lamb $lamb ($(( 27 * NA )))"
echo "watch with: squeue --me    logs in: logs/pb-sc-*"
