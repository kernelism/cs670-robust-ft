#!/usr/bin/env bash
# Retry wrapper for run_prithvi.sh: finished runs are skipped on restart, so a crash costs one run at most.
cd "$(dirname "$0")/.."
mkdir -p logs/prithvi
for attempt in 1 2 3 4; do
  echo "$(date '+%F %T') supervisor attempt $attempt" >> logs/prithvi/timeline.txt
  if bash clip_fmow/run_prithvi.sh >> logs/prithvi_run.out 2>&1; then exit 0; fi
  echo "$(date '+%F %T') supervisor: run_prithvi.sh failed (attempt $attempt)" >> logs/prithvi/timeline.txt
  sleep 30
done
exit 1
