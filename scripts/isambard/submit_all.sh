#!/bin/bash
# Queue everything with dependencies, from the repo root on a login node:
#   bash scripts/isambard/submit_all.sh                                  # Qwen3Guard-Gen-0.6B
#   MODEL=Qwen/Qwen3Guard-Gen-4B bash scripts/isambard/submit_all.sh     # another judge
# (sbatch passes MODEL on to the jobs.)
# 00 smoke -> 01 zero-shot and 02 LoRA-GT (parallel) -> 03 Fisher (after 02) -> 04 certify (after 03).
# If the smoke test fails, the rest is cancelled by Slurm (afterok).

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard

smoke=$(sbatch --parsable $S/00_smoke.sh)
zero=$(sbatch --parsable --dependency=afterok:$smoke $S/01_zero_shot.sh)
train=$(sbatch --parsable --dependency=afterok:$smoke $S/02_lora_gt_aegis.sh)
# Fisher and certify also need the smoke test to pass (afterok), but one failed (u, n) task
# should not stop them (afterany on the array). A comma means both conditions.
fisher=$(sbatch --parsable --dependency=afterok:$smoke,afterany:$train $S/03_fisher_aegis.sh)
cert=$(sbatch --parsable --dependency=afterok:$smoke,afterany:$fisher $S/04_certify_aegis.sh)

echo "model ${MODEL:-Qwen/Qwen3Guard-Gen-0.6B}"
echo "smoke $smoke | zero-shot $zero | LoRA-GT $train (18 tasks) | Fisher $fisher (3 tasks) | certify $cert"
echo "watch with: squeue --me    logs in: logs/"
