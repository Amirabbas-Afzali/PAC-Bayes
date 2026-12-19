# Shared grid of the scaled n-sweep (sourced by 22-25): any MODEL and DATASET (env.sh), and the
# adapters in ADAPTERS (space-separated type:rank, default all six below). Task index ->
#   seed = SEEDS[i % 3], adapter = ADAPTERS[(i / 3) % NA], n = NS[i / (3 NA)]   (N_TASKS tasks)
# Seed k trains with --seed k on the subset of subsample seed k - 1, as sweep_grid.sh. The pool tail
# RESERVE = 4,000 is held back (2,000 labelled held-out for reporting + 2,000 fresh unlabelled prompts
# for the certified loss), so the largest n is 24,984 on every dataset.
#   loraxs:r     LoRA-XS, r x r latent per module
#   tinylora:u   TinyLoRA, u scalars per layer (weight-tied), SVD frame of rank 4 (Lamb's setting)
#   vera:r       VeRA, shared random projections of rank r, lambda_b and lambda_d trained
#   lora:r       LoRA, A and B trained
read -r -a ADAPTER_LIST <<< "${ADAPTERS:-loraxs:2 loraxs:4 loraxs:8 tinylora:4 vera:256 lora:1}"
# NS_LIST overrides the n grid (e.g. NS_LIST="1000 2000 4000 8000" for a larger model)
read -r -a NS <<< "${NS_LIST:-1000 2000 3000 4000 8000 12000 16000 20000 24984}"
SEEDS=(1 2 3)
RESERVE=4000
NA=${#ADAPTER_LIST[@]}
N_TASKS=$(( 3 * NA * ${#NS[@]} ))
# Learning rates: Lamb's 1e-3 for every adapter he uses; VeRA needs a larger one (its paper uses
# 4e-3 to 1e-2): check it with 22_scale_lr_check.sh first and set VERA_LR.
VERA_LR="${VERA_LR:-4e-3}"

adapter_args() {  # $1 = type:rank -> ATYPE R TAG LR AARGS (extra train/Fisher arguments)
    ATYPE="${1%%:*}"; R="${1##*:}"; AARGS=(); LR=1e-3
    case "$ATYPE" in
        loraxs)   ATYPE=lora_xs;   TAG="loraxs_r$R" ;;
        tinylora) ATYPE=tiny_lora; TAG="tinylora_u${R}_svdr4_tied"; AARGS=(--svd_rank 4 --weight_tying) ;;
        vera)     TAG="vera_r$R"; LR="$VERA_LR" ;;
        lora)     TAG="lora_r$R" ;;
        *) echo "unknown adapter $1" >&2; exit 1 ;;
    esac
}

grid_task() {
    SEED=${SEEDS[$(( $1 % 3 ))]}
    adapter_args "${ADAPTER_LIST[$(( ($1 / 3) % NA ))]}"
    N=${NS[$(( $1 / (3 * NA) ))]}
    SS=$(( SEED - 1 ))
}

fisher_task() {
    SEED=${SEEDS[$(( $1 % 3 ))]}
    adapter_args "${ADAPTER_LIST[$(( $1 / 3 ))]}"
}
