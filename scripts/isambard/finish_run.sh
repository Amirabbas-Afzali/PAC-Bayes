#!/bin/bash
# Finish the first Aegis run, from the repo root on a login node:
#   bash scripts/isambard/finish_run.sh
# 1. reruns the training task that crashed (u = 1, n = 4,000: array index 9 of step 2)
# 2. after it: the Fisher's adapter checks again (so they include that run), the held-out
#    evaluation of every subsampled run, and certification of every run (preference_summary.csv).
# Then run `bash scripts/isambard/sync_results.sh` once squeue --me shows nothing left.

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard

train=$(sbatch --parsable --array=9 $S/02_lora_gt_aegis.sh)
heldout=$(sbatch --parsable --dependency=afterany:$train $S/05_heldout_aegis.sh)
fisher=$(sbatch --parsable --dependency=afterany:$train --array=0 $S/03_fisher_aegis.sh)
cert=$(sbatch --parsable --dependency=afterany:$fisher $S/04_certify_aegis.sh)

echo "rerun u=1 n=4000: $train | held-out: $heldout (3 tasks) | Fisher u=1: $fisher | certify: $cert"
echo "watch with: squeue --me"
