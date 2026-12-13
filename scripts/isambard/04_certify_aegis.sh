#!/bin/bash
# Step 4: re-certify every LoRA-GT adapter of step 2 (all u and n) with the preference codes of
# step 3, and collect one table. No GPU work, seconds in total: run it on a login node,
#   bash scripts/isambard/04_certify_aegis.sh
# or let submit_all.sh queue it after steps 2 and 3.

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-certify
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh
for U in 1 2 4; do
    for RUN in $ROOT/tinylora_u${U}_svdr4_tied_n_*_s_1; do
        echo "=== $RUN"
        uv run python src/certify_preference.py --run_dir "$RUN" \
            --fisher_dir "$ROOT/fisher/tinylora_u${U}_svdr4_tied_s_1"
    done
done
uv run python src/collect_results.py --root "$ROOT" --out "$ROOT/preference_summary.csv"
echo "Job finished at $(date)"
