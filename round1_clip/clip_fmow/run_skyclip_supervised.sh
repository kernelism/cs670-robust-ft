#!/usr/bin/env bash
# SkyCLIP ViT-B/32 run, same protocol as
# run_remoteclip.sh. Retries
# up to 4 times (finished runs are skipped on restart).
cd "$(dirname "$0")/.."
mkdir -p logs/skyclip
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore::UserWarning
# (no wait: run on its own)
for attempt in 1 2 3 4; do
  echo "$(date '+%F %T') supervisor attempt $attempt" >> logs/skyclip/timeline.txt
  if bash clip_fmow/run_remoteclip.sh skyclip >> logs/skyclip_run.out 2>&1; then exit 0; fi
  echo "$(date '+%F %T') supervisor: run_remoteclip.sh failed (attempt $attempt)" >> logs/skyclip/timeline.txt
  sleep 30
done
exit 1
