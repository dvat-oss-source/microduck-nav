#!/bin/bash
# Train one task on the PC with the setup of training/FINAL_REPORT.md. Run it through queue.sh.
#   bash training/pc/train.sh TASK NAME ITERATIONS [RESUME_CKPT] [ENVS] [SEED]
# ITERATIONS are added to the iteration of RESUME_CKPT. Output: /root/microduck/runs/NAME.
set -euo pipefail
cd "$(dirname "$0")/../.."
source training/pc/env.sh
echo -500 >/proc/self/oom_score_adj 2>/dev/null || true
TASK=$1 NAME=$2 ITERS=$3 CKPT=${4:-} ENVS=${5:-} SEED=${6:-1}
# Two jobs share the 8 GB GPU. A spill into shared memory is 10 times slower, so size from the free VRAM:
# 0.93 MiB for each environment, 600 MiB kept free, at most 3840. The setup also needs a 4 GB RAM peak.
for _ in {1..180}; do (( $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) >= 4200 )) && break; sleep 10; done
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
FIT=$(( (FREE - 600) * 100 / 93 / 256 * 256 )); (( FIT > 3840 )) && FIT=3840
[[ -z $ENVS ]] && ENVS=$FIT
(( ENVS <= FIT && ENVS >= 1024 )) || { echo "no VRAM for $ENVS environments (fits: $FIT, free: $FREE MiB)"; exit 3; }
OUT=$DUCK/runs/$NAME
[[ -e $OUT ]] && { echo "$OUT exists, use a new name"; exit 2; }
mkdir -p "$OUT"
RESUME=()
if [[ -n $CKPT && $CKPT != - ]]; then
  mkdir -p "$OUT/logs/rsl_rl/$TASK/resume_from"
  cp "$CKPT" "$OUT/logs/rsl_rl/$TASK/resume_from/"
  RESUME=(--agent.resume True --agent.load-run '^resume_from$' --agent.load-checkpoint "^$(basename "$CKPT" | sed 's/\./\\./g')$")
fi
sha256sum training/*.py >"$OUT/sources.sha256"
[[ ${#RESUME[@]} -gt 0 ]] && sha256sum "$CKPT" >>"$OUT/sources.sha256"
cp training/tasks.py training/handoff.py "$OUT/"
cd "$OUT"
START=$(date +%s)
CODE=0
$PY -m training.launch "$TASK" --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS" \
  --agent.save-interval 100 --agent.logger tensorboard --agent.seed "$SEED" "${RESUME[@]}" >"$OUT/train.log" 2>&1 || CODE=$?
echo "$NAME,$(date -Is),$(($(date +%s) - START)),exit=$CODE" >>"$DUCK/runs/train_hours.csv"
exit $CODE
