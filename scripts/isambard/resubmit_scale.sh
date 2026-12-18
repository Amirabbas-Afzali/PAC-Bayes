#!/bin/bash
# Resubmit the scaled sweep (24 ours, 25 Lamb) for every setting, with only the tasks that have no
# result yet (Fishers must exist). Ours gets 24 h: training plus the gradient pass at large n does
# not fit in 10 h (Qwen from n ~ 8k, VeRA from 16k). Each array is submitted separately and a refused
# sbatch (e.g. per-user job limit) is reported, not fatal: rerun this script later for the rest.
#   HF_HUB_OFFLINE=1 bash scripts/isambard/resubmit_scale.sh            (THROTTLE=20, TIME=24:00:00)
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard
export ADAPTERS="${ADAPTERS:-loraxs:2 loraxs:4 loraxs:8 tinylora:4 vera:256 lora:1}"
export VERA_LR="${VERA_LR:-4e-3}"
THROTTLE="${THROTTLE:-20}"
TIME="${TIME:-24:00:00}"
SETTINGS=("meta-llama/Llama-Guard-3-1B nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
          "Qwen/Qwen3Guard-Gen-0.6B nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
          "meta-llama/Llama-Guard-3-1B PKU-Alignment/BeaverTails"
          "Qwen/Qwen3Guard-Gen-0.6B PKU-Alignment/BeaverTails")

todo() {  # $1 = ours | lamb -> comma list of grid indices without a result
    local kind=$1 list=() i
    source $S/scale_grid.sh
    for (( i = 0; i < 27 * NA; i++ )); do
        grid_task "$i"
        if [[ $kind == ours ]]; then
            [[ -f "$ROOT/sweep/${TAG}_n_${N}_e6_s_${SEED}/preserve_damped.json" ]] || list+=("$i")
        else
            [[ "$ATYPE" == vera ]] && continue
            local suf=""; [[ $SS -gt 0 ]] && suf="_ss$SS"
            ls "$ROOT/${TAG}_n_${N}${suf}_s_${SEED}"/quantized_b_4*/final_results.json >/dev/null 2>&1 \
                || list+=("$i")
        fi
    done
    local IFS=,; echo "${list[*]}"
}

for SET in "${SETTINGS[@]}"; do
    read -r MODEL DATASET <<< "$SET"
    export MODEL DATASET
    ROOT="experiments/${DATASET##*/}/${MODEL##*/}"
    for kind in ours lamb; do
        idx=$(todo $kind)
        if [[ -z "$idx" ]]; then echo "$ROOT $kind: complete"; continue; fi
        n=$(tr ',' '\n' <<< "$idx" | wc -l)
        if [[ $kind == ours ]]; then
            job=$(sbatch --parsable --time="$TIME" --array="$idx%$THROTTLE" $S/24_scale_ours.sh 2>&1)
        else
            job=$(sbatch --parsable --array="$idx%$THROTTLE" $S/25_scale_lamb.sh 2>&1)
        fi
        echo "$ROOT $kind: $n tasks -> $job"
    done
done
echo "check with: squeue --me"
