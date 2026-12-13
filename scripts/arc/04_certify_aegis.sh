#!/bin/bash
# Step 4: re-certify every LoRA-GT adapter of step 2 with the preference codes of step 3. CPU only,
# seconds per run: no forward passes, only results files, certificate files and the Fisher.
#   sbatch scripts/arc/04_certify_aegis.sh      (or run it by hand: bash scripts/arc/04_certify_aegis.sh)
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --job-name=pb-certify
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

source scripts/arc/env.sh
ROOT=experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B
for U in 1 2 4; do
    for RUN in $ROOT/tinylora_u${U}_svdr4_tied_n_*_s_1; do
        echo "=== $RUN"
        uv run python src/certify_preference.py --run_dir "$RUN" \
            --fisher_dir "$ROOT/fisher/tinylora_u${U}_svdr4_tied_s_1"
    done
done
