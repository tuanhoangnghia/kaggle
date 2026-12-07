#!/bin/bash
# Sequential GPU queue with OOM retry (GPU is shared with other users on this server).
# Usage: logs/gpu_queue.sh <queue_file>; each line: "<logfile> <command...>"
cd "$(dirname "$0")/.."
while IFS= read -r line; do
  [ -z "$line" ] && continue
  log=${line%% *}; cmd=${line#* }
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
    bash -c "$cmd" > "$log" 2>&1
    if grep -qE "OutOfMemoryError|CUDA error|out of memory" "$log"; then echo "$(date +%T) OOM retry $attempt: $log"; sleep 180; else echo "$(date +%T) done: $log"; break; fi
  done
done < "$1"
echo QUEUE DONE
