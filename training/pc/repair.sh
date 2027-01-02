#!/bin/bash
# Run one line of repair.queue through the existing serialized PC queue.
# Use a separate checkout containing inputs/{carry_walk,lie_down}/model_*.pt,
# the locked models, three teacher exports and the walking bank.
set -euo pipefail
cd "$(dirname "$0")/../.."
source training/pc/env.sh
export MICRODUCK_ROOT="$NAV/models/locked" MICRODUCK_RL_ROOT="$DUCK/microduck_rl"
export OMP_NUM_THREADS=2
mode=$1 task=$2
# queue.sh holds the exclusive GPU lock. Archive incomplete output only when
# that queue explicitly retries a command, never during a status check.
archive_attempt() {
    local dest="$1.attempt-$(date +%s%N)"
    mv -T "$1" "$dest"
    echo "Preserved incomplete output in $dest"
}
skills=walk,kick_from_walk,deep_squat
run="$(basename "$NAV")_$task"
out=$DUCK/runs/$run
if [[ $task == multi_skill_distilled ]]; then
    out=$DUCK/distill/$run
    case $mode in
        train)
            if [[ -s "$out/distill_report.json" ]]; then
                "$PY" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["epoch"] != 230)' "$out/distill_report.json"
                exit 0
            fi
            if [[ ! -e "$out/collected" ]]; then
                # If collection stopped between the two NPZ writes, rebuild
                # from the original data. Never append the same seeds twice.
                if [[ -e "$out" ]]; then archive_attempt "$out"; fi
                # Keep the original teacher data and student untouched.
                mkdir "$out"
                cp -r "$DUCK/distill/train" "$out/train"
                cp "$DUCK/distill/wide_r4/student.pt" "$out/student.pt"
                "$PY" -m training.distill collect_changes kick_from_walk \
                    "$MICRODUCK_ROOT/upstream/policies/alpha_walking.onnx" \
                    training/runs/exports/kick_from_walk/c03_model_1998/kick_from_walk.onnx \
                    "$out/train" --skills "$skills" --student "$out/student.pt" \
                    --seed 3000 --episodes 8 --append >"$out/collect.log" 2>&1
                touch "$out/collected"
            fi
            "$PY" -m training.distill fit "$out/train" "$out/student.pt" \
                --heldout "$DUCK/distill/heldout" --skills "$skills" --device cuda \
                --resume --epochs 230 --fused --hidden 512,512,256 --batch 512 \
                --lr 1e-3 --final-lr 1e-5 --transition-weight 5 >>"$out/fit.log" 2>&1
            ;;
        evaluate)
            test -s "$out/distill_report.json"
            if [[ -d "$out/eval" ]]; then archive_attempt "$out/eval"; fi
            export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
            "$PY" -m tools.distill_accept "$out/student.pt" --isolate-mjlab --skills "$skills" \
                --seeds 1000-1009 --out-dir "$out/eval" >"$out/eval.log" 2>&1
            ;;
        *) exit 2 ;;
    esac
    exit 0
fi

case $mode in
    train)
        source_run=$3 model=$4 iterations=$5
        if [[ $source_run == inputs ]]; then
            ckpt=("$NAV/inputs/$task/model_$model.pt")
        else
            ckpt=("$DUCK/runs/$source_run/logs/rsl_rl/$task"/20*/model_"$model".pt)
        fi
        [[ ${#ckpt[@]} == 1 && -s ${ckpt[0]} ]]
        if [[ -e "$out/trained" ]]; then exit 0; fi
        if [[ -d "$out" ]]; then
            archive_attempt "$out"
        fi
        # Resume the most advanced complete checkpoint across attempts.
        # An interrupted torch.save may leave an incomplete ZIP archive.
        shopt -s nullglob
        candidates=("$out".attempt-*/logs/rsl_rl/"$task"/20*/model_*.pt)
        if (( ${#candidates[@]} )); then
            end=$((model + iterations))
            latest=$("$PY" -c '
import sys, zipfile
from pathlib import Path
for path in sorted(map(Path, sys.argv[1:]), key=lambda p: int(p.stem[6:]), reverse=True):
    if zipfile.is_zipfile(path):
        print(path)
        break
' "${candidates[@]}")
            if [[ -n $latest ]]; then
                number=${latest##*/model_}
                number=${number%.pt}
                if (( number > model && number < end )); then
                    ckpt=("$latest")
                    iterations=$((end - number))
                fi
            fi
        fi
        # The all-collision task failed to capture a CUDA graph at 4096.
        envs=4096
        if [[ $task == lie_down ]]; then envs=2048; fi
        # The previous turn run produced NaN losses at update 5048.
        if [[ $task == turn_fast ]]; then export DUCK_PPO_FP16=0; fi
        bash training/pc/train.sh "$task" "$run" "$iterations" "${ckpt[0]}" "$envs"
        touch "$out/trained"
        ;;
    evaluate)
        test -e "$out/trained"
        ckpt=$(find "$out/logs/rsl_rl/$task" -path '*/20*/model_*.pt' | sort -V | tail -1)
        test -s "$ckpt"
        report=$out/eval
        if [[ -n ${3:-} ]]; then
            # Evaluate a selected earlier checkpoint without replacing final scores.
            [[ $3 =~ ^[0-9]+$ ]] || exit 2
            ckpt="$(dirname "$ckpt")/model_$3.pt"
            test -s "$ckpt"
            report=$out/eval_$3
        fi
        if [[ -d "$report" ]]; then archive_attempt "$report"; fi
        mkdir -p "$report"
        exec >"$report.log" 2>&1
        "$PY" -m training.verify_export "$task" "$ckpt" --out "$report"
        args=()
        if [[ $task == pick_from_walk || $task == carry_walk ]]; then
            "$PY" -m training.baselines "$task" --seeds 1000-1009 --out "$report/base.json"
            args=(--baseline "$report/base.json")
        fi
        "$PY" -m training.evaluate "$task" "$report/$task.onnx" --seeds 1000-1009 \
            --out "$report/mjlab.json" "${args[@]}"
        if [[ $task == carry_walk ]]; then
            "$PY" -m tools.carry_nav_accept "$report/$task.onnx" \
                --walker training/runs/exports/carry_walk/walkinit_model_9999/carry_walk.onnx \
                --seeds 1000-1009 --out-dir "$report/nav"
        else
            "$PY" -m tools.nav_accept "$task" "$report/$task.onnx" --seeds 1000-1009 --out-dir "$report/nav"
        fi
        ;;
    *) exit 2 ;;
esac
