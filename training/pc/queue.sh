#!/bin/bash
# Run every line of a queue file in order while holding the shared GPU lock.
#   bash training/pc/queue.sh QUEUE_FILE
# Lines already in QUEUE_FILE.done are skipped, so a restarted queue continues.
# "touch QUEUE_FILE.stop" ends the queue after the current line.
set -u
cd "$(dirname "$0")/../.."
source training/pc/env.sh
Q=$(realpath "$1")
exec 9>"$Q.lock"; flock -n 9 || { echo "$(date -Is) already running"; exit 0; }
echo "$(date -Is) waiting for the GPU lock" >>"$Q.log"
exec 8>>/root/yam-bench/exclusive.lock; flock 8
echo "$(date -Is) lock held, pid $$" >>"$Q.log"
touch "$Q.done"
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  [[ -e "$Q.stop" ]] && { echo "$(date -Is) stop file" >>"$Q.log"; break; }
  grep -qxF -- "$line" "$Q.done" && continue
  echo "$(date -Is) START $line" >>"$Q.log"
  bash -c "$line" >>"$Q.log" 2>&1 </dev/null 8>&- 9>&-
  code=$?
  echo "$(date -Is) END exit=$code" >>"$Q.log"
  [[ $code == 0 ]] && echo "$line" >>"$Q.done"
done <"$Q"
echo "$(date -Is) QUEUE FINISHED" >>"$Q.log"
