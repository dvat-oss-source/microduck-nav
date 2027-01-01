#!/bin/bash
# Run one bounded experiment from the serial PC evaluation queue.
# Training shares the machine-wide GPU lock. Reports stay in the new checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
source training/pc/env.sh
export MICRODUCK_ROOT="$NAV/models/locked" MICRODUCK_RL_ROOT="$DUCK/microduck_rl" OMP_NUM_THREADS=${PILOT_THREADS:-2}
task=$1
run="$(basename "$NAV")_$task"
out="$DUCK/runs/$run"
case "$task" in
    dance_steps) source_run=repair_1227d_dance_steps; model=4600; updates=100; envs=4096 ;;
    grasp_v2) source_run=inputs; model=999; updates=150; envs=1024 ;;
    grasp_v3) source_run=inputs; model=850; updates=150; envs=512 ;;
    lie_retry)
        task=lie_down
        source_run=smoke_1227g_lie_p3
        screen="$NAV/results/$source_run/screen/mjlab.json"
        if [[ ${PILOT_TRAIN_ONLY:-0} == 1 && ! -e $screen ]]; then
            # The original pilot already ran this diagnostic before the queue.
            screen="$DUCK/runs/$source_run/eval/mjlab.json"
            "$PY" -c 'import json,sys
r=json.load(open(sys.argv[1]))
if (r["task"], r["seeds"], r["onnx_sha256"]) != ("lie_down", [1000,1001], "b0a2e249f8380ca8c3045f3218e4ac115c57f161dfddfe5daeb91dff5bf47556"):
    raise SystemExit("Unexpected pilot screen")' "$screen"
        fi
        test -s "$screen"
        decision=$("$PY" -m training.pc.pilot_gate --screen "$screen")
        [[ $decision == retry ]] || exit 0
        last=$(find "$DUCK/runs/$source_run/logs/rsl_rl/$task" -path '*/20*/model_*.pt' | sort -V | tail -1)
        model=${last##*/model_}
        model=${model%.pt}
        updates=200; envs=2048 ;;
    turn_fast|bow_deep|lie_down|pick_from_walk)
        # Score the existing pilot after its training process finishes.
        source_run=${2:?missing pilot run}
        [[ $source_run =~ ^smoke_1227[a-z]_[a-z0-9_]+$ ]]
        grep -q "^$source_run,.*exit=0$" "$DUCK/runs/train_hours.csv"
        out="$DUCK/runs/$source_run"
        updates=0 ;;
    *) exit 2 ;;
esac
if (( updates )); then
    if [[ $source_run == inputs ]]; then
        start=("$NAV/inputs/$task/model_$model.pt")
    else
        start=("$DUCK/runs/$source_run/logs/rsl_rl/$task"/20*/model_"$model".pt)
    fi
    [[ ${#start[@]} == 1 && -s ${start[0]} ]]
    if [[ ! -e "$out/trained" ]]; then
        (
            flock 8
            # The GPU can finish before the serial evaluator reaches this pilot.
            if [[ -e "$out/trained" ]]; then exit 0; fi
            # A failed CUDA allocation can leave a run directory before update 0.
            # Preserve it and try once at half size. Never discard learned updates.
            for attempt in 1 2; do
                if [[ -d "$out" ]]; then
                    [[ ! -e "$out.oom" && -s "$out/train.log" ]] || exit 1
                    grep -Eiq 'CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation' "$out/train.log" || exit 1
                    if grep -q 'Learning iteration' "$out/train.log"; then exit 1; fi
                    mv -T "$out" "$out.oom"
                    envs=$((envs / 2))
                    echo "Preserved $out.oom. Retrying $task at $envs environments."
                fi
                while (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) < 3500000 )); do sleep 20; done
                if bash training/pc/train.sh "$task" "$run" "$updates" "${start[0]}" "$envs"; then
                    break
                else
                    code=$?
                    if [[ $attempt == 2 || ! -d "$out" ]]; then exit "$code"; fi
                fi
            done
            touch "$out/trained"
        ) 8>>/root/yam-bench/exclusive.lock
    fi
fi
if [[ ${PILOT_TRAIN_ONLY:-0} == 1 ]]; then exit 0; fi
ckpt=$(find "$out/logs/rsl_rl/$task" -path '*/20*/model_*.pt' | sort -V | tail -1)
test -s "$ckpt"
dir="$NAV/results/$(basename "$out")"
mkdir -p "$NAV/results"
# Do not rerun reserved seeds or replace completed results on a queue retry.
exec 7>"$dir.lock"
flock -n 7 || exit 75
if [[ -e "$dir/final" || -e "$dir/outcome" ]]; then
    echo "Preserving existing results in $dir"
    test -s "$dir/outcome"
    exit
fi
if [[ -d "$dir" ]]; then
    mv -T "$dir" "$dir.interrupted-$(date +%s%N)"
fi
mkdir "$dir"
finish_pilot() {
    local code=$1
    shift
    trap - EXIT
    if (( code != 0 )); then
        echo "$(date -Is) $task exit=$code $dir" >>"$NAV/results/errors.log"
        # A killed development worker can recover after memory is released.
        # Do not retry a failed policy, a completed run, or a final run here.
        if [[ $code == 137 && ! -e "$dir/final" && ! -e "$dir/outcome" && ! -e "$dir.retry" ]]; then
            touch "$dir.retry"
            export PILOT_THREADS=1 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
            for attempt in {1..30}; do
                if (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) >= 3500000 )); then
                    exec 7>&-
                    exec bash "$NAV/training/pc/pilot.sh" "$@"
                fi
                sleep 10
            done
        fi
    fi
    exit "$code"
}
trap 'finish_pilot "$?" "$@"' EXIT
exec >"$dir/eval.log" 2>&1
flags=()
if [[ $task == grasp_* ]]; then flags=(--mouth policy); fi
"$PY" -m training.verify_export "$task" "$ckpt" --out "$dir" "${flags[@]}"
evaluate() {
    local dest=$1 seeds=$2
    shift 2
    local args=()
    if [[ $task == pick_from_walk ]]; then
        "$PY" -m training.baselines "$task" --seeds "$seeds" --out "$dest/base.json"
        args=(--baseline "$dest/base.json")
    fi
    "$PY" -m training.evaluate "$task" "$dir/$task.onnx" --seeds "$seeds" --out "$dest/mjlab.json" "${args[@]}"
    if [[ $seeds != 1000-1001 ]]; then
        "$PY" -m tools.nav_accept "$task" "$dir/$task.onnx" --seeds "$seeds" --out-dir "$dest/nav" "$@"
    fi
}

if [[ $task == grasp_* ]]; then
    evaluate "$dir" 1000-1001
    echo diagnostic_only >"$dir/outcome"
    exit 0
fi
if [[ $task == lie_down ]]; then
    mkdir "$dir/screen"
    evaluate "$dir/screen" 1000-1001
    # Skip the full run if this subset alone already exceeds a failure limit.
    decision=$("$PY" -m training.pc.pilot_gate --screen "$dir/screen/mjlab.json")
    if [[ $decision == retry ]]; then echo screen_failed >"$dir/outcome"; exit 0; fi
fi
evaluate "$dir" 1000-1009
result=$("$PY" -m training.pc.pilot_gate "$dir" "$task")
echo "development: $result"
if [[ $result == ready ]]; then
    mkdir "$dir/final"
    evaluate "$dir/final" 2000-2009 --final
    result=$("$PY" -m training.pc.pilot_gate "$dir" "$task" --final)
    if [[ $result == ready ]]; then
        echo final_passed >"$dir/outcome"
    else
        echo final_failed >"$dir/outcome"
    fi
else
    echo development_failed >"$dir/outcome"
fi
