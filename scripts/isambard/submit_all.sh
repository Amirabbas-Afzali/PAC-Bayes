#!/bin/bash
# Queue everything with dependencies, from the repo root on a login node:
#   bash scripts/isambard/submit_all.sh
# 00 smoke -> 01 zero-shot and 02 LoRA-GT (parallel) -> 03 Fisher (after 02) -> 04 certify (after 03).
# If the smoke test fails, the rest is cancelled by Slurm (afterok).

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard

smoke=$(sbatch --parsable $S/00_smoke.sh)
zero=$(sbatch --parsable --dependency=afterok:$smoke $S/01_zero_shot.sh)
train=$(sbatch --parsable --dependency=afterok:$smoke $S/02_lora_gt_aegis.sh)
# afterany: one failed (u, n) task should not stop the Fisher or the certificates of the others
fisher=$(sbatch --parsable --dependency=afterany:$train $S/03_fisher_aegis.sh)
cert=$(sbatch --parsable --dependency=afterany:$fisher $S/04_certify_aegis.sh)

echo "smoke $smoke | zero-shot $zero | LoRA-GT $train (18 tasks) | Fisher $fisher (3 tasks) | certify $cert"
echo "watch with: squeue --me    logs in: logs/"
