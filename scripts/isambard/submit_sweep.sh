#!/bin/bash
# Queue the n-sweep from the repo root on a login node:
#   MODEL=meta-llama/Llama-Guard-3-1B HF_HUB_OFFLINE=1 bash scripts/isambard/submit_sweep.sh
# 16 Fisher (9 tasks) -> 17 ours (81 tasks, after 16); 18 Lamb (81 tasks) runs alongside.
# Optional: THROTTLE=20 limits how many tasks of each array run at once.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard
T=""; [[ -n "${THROTTLE:-}" ]] && T="%$THROTTLE"
export MODEL="${MODEL:-meta-llama/Llama-Guard-3-1B}"
fisher=$(sbatch --parsable $S/16_sweep_fisher.sh)
ours=$(sbatch --parsable --array=0-80$T --dependency=afterany:$fisher $S/17_sweep_ours.sh)
lamb=$(sbatch --parsable --array=0-80$T $S/18_sweep_lamb.sh)
echo "model $MODEL | Fisher $fisher (9) | ours $ours (81, after Fisher) | Lamb $lamb (81)"
echo "watch with: squeue --me    logs in: logs/pb-sw-*"
