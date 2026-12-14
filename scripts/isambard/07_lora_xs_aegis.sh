#!/bin/bash
# Step 7: Lamb et al.'s LoRA-XS on $MODEL and Aegis 2.0: train, quantise (2, 3, 4 bits), certify with
# his code, Brier bounds. LoRA-XS has r^2 numbers per adapted matrix (784 / 3,136 for r = 2 / 4 on a
# 28-layer model), enough to overfit a few thousand examples: the regime where a generalization gap
# can appear. One array task per (r, n):
#   r in {2, 4};  n in {1000, 2000, 4000, 8000, full}
#   MODEL=meta-llama/Llama-Guard-3-1B sbatch scripts/isambard/07_lora_xs_aegis.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-loraxs
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-9

source scripts/isambard/env.sh
RS=(2 4)
NS=(1000 2000 4000 8000 full)
R=${RS[$((SLURM_ARRAY_TASK_ID % 2))]}
N=${NS[$((SLURM_ARRAY_TASK_ID / 2))]}
echo "LoRA-XS r = $R, n = $N"

NARG=()
[ "$N" != "full" ] && NARG=(--n_train "$N")
uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type lora_xs --rank "$R" --quant_bits 2,3,4 ${NARG[@]+"${NARG[@]}"}

if [ "$N" = "full" ]; then
    # the full-pool run is the one with the largest n
    RUN=$(ls -d $ROOT/loraxs_r${R}_n_*_s_1 | awk -F'_n_' '{split($2, a, "_"); print a[1], $0}' | sort -n | tail -1 | cut -d" " -f2)
else
    RUN=$ROOT/loraxs_r${R}_n_${N}_s_1
fi
uv run python src/run_brier_bounds.py --run_dir "$RUN"
echo "Job finished at $(date)"
