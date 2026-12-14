#!/bin/bash
# Llama Guard 3 1B: look for a generalization gap. From the repo root on a login node:
#   bash scripts/isambard/next_llama.sh
# Queues, all on Llama Guard 3 1B and Aegis 2.0:
#   now   held-out evaluation of the LoRA-GT runs already trained (n = 500 ... 8,000)
#   now   LoRA-XS training, r in {2, 4} x n in {1,000, 2,000, 4,000, 8,000, full}   (10 tasks)
#   now   LoRA-GT at n = 100 and 200, u in {1, 2, 4}                                  (6 tasks)
#   now   the reference Fisher in the LoRA-XS frames r = 2, 4                         (2 tasks)
#   after the training: held-out evaluation of every new subsampled run
# The model is gated: with HF_TOKEN set in this shell the jobs use it; without it they run
# offline from the cache (Llama Guard was downloaded by the first Llama run).

set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard
export MODEL=meta-llama/Llama-Guard-3-1B
if [ -z "${HF_TOKEN:-}" ]; then export HF_HUB_OFFLINE=1; fi

held_now=$(sbatch --parsable $S/05_heldout_aegis.sh)
xs=$(sbatch --parsable $S/07_lora_xs_aegis.sh)
gt_small=$(NLIST="100 200" sbatch --parsable --array=0-5 $S/02_lora_gt_aegis.sh)
fisher_xs=$(sbatch --parsable $S/06_fisher_loraxs.sh)
held_after=$(sbatch --parsable --dependency=afterany:$xs:$gt_small:$held_now $S/05_heldout_aegis.sh)

echo "model $MODEL (offline: ${HF_HUB_OFFLINE:-0})"
echo "held-out now $held_now | LoRA-XS $xs (10) | LoRA-GT n=100,200 $gt_small (6) | Fisher LoRA-XS $fisher_xs (2) | held-out after $held_after"
echo "watch with: squeue --me     then: bash $S/sync_results.sh"
