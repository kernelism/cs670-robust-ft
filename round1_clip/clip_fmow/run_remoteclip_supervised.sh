#!/usr/bin/env bash
# Retry wrapper for run_remoteclip.sh: finished runs are skipped on restart, so a crash costs one run at most.
cd "$(dirname "$0")/.."
mkdir -p logs/remoteclip
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore::UserWarning
if [ ! -f out_remoteclip/remoteclip_arch.txt ]; then
  (cd clip_fmow && ../.venv/Scripts/python -u remoteclip_act_check.py > ../logs/remoteclip/act_check.log 2>&1)
fi
export REMOTECLIP_ARCH=$(cat out_remoteclip/remoteclip_arch.txt)
echo "$(date '+%F %T') REMOTECLIP_ARCH=$REMOTECLIP_ARCH" >> logs/remoteclip/timeline.txt
for attempt in 1 2 3 4; do
  echo "$(date '+%F %T') supervisor attempt $attempt" >> logs/remoteclip/timeline.txt
  if bash clip_fmow/run_remoteclip.sh remoteclip clip_b32 >> logs/remoteclip_run.out 2>&1; then exit 0; fi
  echo "$(date '+%F %T') supervisor: run_remoteclip.sh failed (attempt $attempt)" >> logs/remoteclip/timeline.txt
  sleep 30
done
exit 1
