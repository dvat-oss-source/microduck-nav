#!/bin/bash
# Fit the combined policy on the PC. Run it through queue.sh.
#   bash training/pc/distill.sh NAME [arguments of training.distill fit]
# Data: /root/microduck/distill/{train,heldout}. Output: /root/microduck/distill/NAME.
set -euo pipefail
cd "$(dirname "$0")/../.."
source training/pc/env.sh
D=$DUCK/distill NAME=$1; shift
[[ -e $D/$NAME ]] && { echo "$D/$NAME exists, use a new name"; exit 2; }
mkdir -p "$D/$NAME"
$PY -m training.distill fit "$D/train" "$D/$NAME/student.pt" --heldout "$D/heldout" --device cuda "$@" >"$D/$NAME/fit.log" 2>&1
tail -1 "$D/$NAME/fit.log"
