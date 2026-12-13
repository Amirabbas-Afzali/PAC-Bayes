#!/bin/bash
# Step 2: Lamb et al.'s LoRA-GT on Llama Guard 3 1B and Aegis 2.0: train, quantise (2, 3, 4 bits),
# certify, then Brier bounds. One array task per (u, n):
#   u in {1, 2, 4} (r = 4, as in their paper)
#   n in {500, 1000, 2000, 4000, 8000, full}: nested random subsets of the training pool for the
#   data-limited setting; "full" (28,984) reproduces their numbers.
#   sbatch scripts/isambard/02_lora_gt_aegis.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-loragt
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-17

source scripts/isambard/env.sh
US=(1 2 4)
NS=(500 1000 2000 4000 8000 full)
U=${US[$((SLURM_ARRAY_TASK_ID % 3))]}
N=${NS[$((SLURM_ARRAY_TASK_ID / 3))]}
echo "u = $U, n = $N"

NARG=()
[ "$N" != "full" ] && NARG=(--n_train "$N")
uv run python src/run_pipeline.py --base_model "$MODEL" --dataset_name "$AEGIS" \
    --adapter_type tiny_lora --rank "$U" --svd_rank 4 --weight_tying --global_scale \
    --quant_bits 2,3,4 ${NARG[@]+"${NARG[@]}"}

if [ "$N" = "full" ]; then
    RUN=$(ls -d $ROOT/tinylora_u${U}_svdr4_tied_n_*_s_1 | grep -v -E '_n_(500|1000|2000|4000|8000)_s_1$')
else
    RUN=$ROOT/tinylora_u${U}_svdr4_tied_n_${N}_s_1
fi
uv run python src/run_brier_bounds.py --run_dir "$RUN"
echo "Job finished at $(date)"
