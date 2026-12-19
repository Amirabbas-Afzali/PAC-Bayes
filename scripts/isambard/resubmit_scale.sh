#!/bin/bash
# Submit the scaled sweep's missing tasks (24 ours, 25 Lamb) for every setting, staying under the
# per-user job limit (QOSMaxSubmitJobPerUserLimit: every array task counts). A task is submitted
# only if it has no result and is not already queued or running; after MAX_TRIES submissions it is
# given up (see logs/feed_tries.txt). Ours gets 24 h (training + gradient pass at large n).
#   one round:          HF_HUB_OFFLINE=1 bash scripts/isambard/resubmit_scale.sh
#   keep feeding (tmux): HF_HUB_OFFLINE=1 bash scripts/isambard/resubmit_scale.sh --loop
# Env: LIMIT (default 95 jobs in the queue), THROTTLE (20 running per array), TIME (24:00:00),
# EVERY (seconds between rounds, 900), MAX_TRIES (3), ADAPTERS, VERA_LR, SETTINGS_LIST, NS_LIST,
# GRAD_MAX_TOKENS, FEED_TAG (own job names / retry log for another set of settings).
cd "$(dirname "$0")/../.."
mkdir -p logs
S=scripts/isambard
export ADAPTERS="${ADAPTERS:-loraxs:2 loraxs:4 loraxs:8 tinylora:4 vera:256 lora:1}"
export VERA_LR="${VERA_LR:-4e-3}"
export GRAD_MAX_TOKENS="${GRAD_MAX_TOKENS:-4096}"
LIMIT="${LIMIT:-95}"; THROTTLE="${THROTTLE:-20}"; TIME="${TIME:-24:00:00}"
EVERY="${EVERY:-900}"; MAX_TRIES="${MAX_TRIES:-3}"
# FEED_TAG: separate job names and retry log for a feeder of other settings (e.g. FEED_TAG=4b)
TAGP="${FEED_TAG:+$FEED_TAG-}"
TRIES="logs/feed_tries${FEED_TAG:+_$FEED_TAG}.txt"; touch "$TRIES"
SETTINGS=("meta-llama/Llama-Guard-3-1B nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
          "Qwen/Qwen3Guard-Gen-0.6B nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
          "meta-llama/Llama-Guard-3-1B PKU-Alignment/BeaverTails"
          "Qwen/Qwen3Guard-Gen-0.6B PKU-Alignment/BeaverTails")
# SETTINGS_LIST="model dataset;model dataset" replaces them (e.g. a larger model on its own grid,
# with ADAPTERS and NS_LIST as it was submitted). Job names keep the index in this list.
if [[ -n "${SETTINGS_LIST:-}" ]]; then IFS=';' read -r -a SETTINGS <<< "$SETTINGS_LIST"; fi

todo() {  # $1 = ours | lamb -> grid indices without a result, one per line
    local kind=$1 i
    source $S/scale_grid.sh
    for (( i = 0; i < N_TASKS; i++ )); do
        grid_task "$i"
        if [[ $kind == ours ]]; then
            [[ -f "$ROOT/sweep/${TAG}_n_${N}_e6_s_${SEED}/preserve_damped.json" ]] || echo "$i"
        else
            [[ "$ATYPE" == vera ]] && continue
            local suf=""; [[ $SS -gt 0 ]] && suf="_ss$SS"
            ls "$ROOT/${TAG}_n_${N}${suf}_s_${SEED}"/quantized_b_4*/final_results.json >/dev/null 2>&1 \
                || echo "$i"
        fi
    done
}

job_setting() {  # $1 = array job id, $2 = ours | lamb -> setting index from its log, or "?"
    local log line i
    log=$(ls logs/pb-sc-"$2"_"$1"_*.out logs/pbsc-*"$2"-*_"$1"_*.out 2>/dev/null | head -1)
    line=$( [[ -n "$log" ]] && grep -m1 "^model .*, dataset " "$log")
    for i in "${!SETTINGS[@]}"; do
        read -r m d <<< "${SETTINGS[$i]}"
        [[ "$line" == "model $m, dataset $d "* ]] && { echo "$i"; return; }
    done
    echo "?"
}

queued() {  # $1 = ours | lamb, $2 = setting index -> its array task ids in the queue, also from
            # arrays submitted under the old job names (pb-sc-ours / pb-sc-lamb, setting read from
            # their logs); "BLOCK" if an old array's setting cannot be told yet (nothing logged)
    squeue --me -h -r -o "%j %F %K" 2>/dev/null | while read -r jn F K; do
        [[ "$K" =~ ^[0-9]+$ ]] || continue
        if [[ "$jn" == "pbsc-$TAGP$1-$2" ]]; then echo "$K"
        elif [[ "$jn" == "pb-sc-$1" ]]; then
            st=$(job_setting "$F" "$1")
            if [[ "$st" == "$2" ]]; then echo "$K"; elif [[ "$st" == "?" ]]; then echo BLOCK; fi
        fi
    done | sort -u
}

tries() { grep -c "^$1 $2\$" "$TRIES" || true; }

round() {  # submit what fits; prints a summary; returns 0 if anything is still to do
    local in_queue left=0 s kind name idx sel n
    in_queue=$(squeue --me -h -r 2>/dev/null | wc -l)
    local slots=$(( LIMIT - in_queue ))
    echo "[$(date +%H:%M)] in queue $in_queue, free slots $slots"
    for s in "${!SETTINGS[@]}"; do
        read -r MODEL DATASET <<< "${SETTINGS[$s]}"
        export MODEL DATASET
        ROOT="experiments/${DATASET##*/}/${MODEL##*/}"
        for kind in ours lamb; do
            name="pbsc-$TAGP$kind-$s"
            q=$(queued "$kind" "$s")
            if grep -q BLOCK <<< "$q"; then
                echo "  $ROOT $kind: an old-named array has not logged its setting yet, wait"
                left=1; continue
            fi
            mapfile -t idx < <(comm -23 <(todo $kind | sort) <(grep -E '^[0-9]+$' <<< "$q" | sort))
            sel=()
            for i in "${idx[@]}"; do
                [[ -z "$i" ]] && continue
                if (( $(tries "$name" "$i") >= MAX_TRIES )); then continue; fi
                left=1
                (( ${#sel[@]} < slots )) && sel+=("$i")
            done
            n=$(grep -cE '^[0-9]+$' <<< "$q" || true)
            (( n > 0 )) && left=1
            if (( ${#sel[@]} == 0 )); then
                echo "  $ROOT $kind: ${#idx[@]} without result, $n queued, nothing submitted"
                continue
            fi
            local list; list=$(IFS=,; echo "${sel[*]}")
            if [[ $kind == ours ]]; then
                job=$(sbatch --parsable --job-name="$name" --time="$TIME" \
                      --array="$list%$THROTTLE" $S/24_scale_ours.sh 2>&1)
            else
                job=$(sbatch --parsable --job-name="$name" --array="$list%$THROTTLE" \
                      $S/25_scale_lamb.sh 2>&1)
            fi
            if [[ "$job" =~ ^[0-9]+$ ]]; then
                for i in "${sel[@]}"; do echo "$name $i" >> "$TRIES"; done
                slots=$(( slots - ${#sel[@]} ))
                echo "  $ROOT $kind: submitted ${#sel[@]} of ${#idx[@]} -> $job"
            else
                echo "  $ROOT $kind: sbatch refused: ${job//$'\n'/ }"
                slots=0
            fi
        done
    done
    return $(( 1 - left ))
}

if [[ "${1:-}" == --loop ]]; then
    while round; do sleep "$EVERY"; done
    echo "all done (or given up after $MAX_TRIES tries: see $TRIES)"
else
    round || echo "nothing left to submit"
fi
