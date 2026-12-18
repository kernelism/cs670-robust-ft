#!/usr/bin/env bash
# Full CLIP ViT-B/16 run on FMoW-WILDS (RTX 5070 Laptop 8 GB, Windows / Git Bash).
# Usage (from the project root):  bash clip_fmow/run_full.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
COMMON="--data ../data --out ../out --workers 4"
FT="--bs 16 --accum 8 --epochs 5 --lr 3e-5 --wd 0.1 --warmup 300"
ALPHAS="0 0.2 0.4 0.5 0.6 0.8 1"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore::UserWarning
mkdir -p ../logs

run() {   # run <logname> <args...>
  local log=../logs/$1.log; shift
  echo "$(date '+%F %T') START $*" | tee -a ../logs/timeline.txt
  local t0=$(date +%s)
  $PY -u clip_fmow.py "$@" > "$log" 2>&1
  echo "$(date '+%F %T') END   $* ($(( $(date +%s) - t0 ))s)" | tee -a ../logs/timeline.txt
}

run base base $COMMON
for s in 0 1 2; do
  V=""; [ "$s" = 0 ] && V="--verify_endpoints"
  run ft_zs_s$s   ft --init zeroshot --seed $s $FT $COMMON
  run ft_lp_s$s   ft --init lp       --seed $s $FT $COMMON
  run wise_zs_s$s wise --init zeroshot --seed $s --alphas $ALPHAS $V $COMMON
  run wise_lp_s$s wise --init lp       --seed $s --alphas $ALPHAS $V $COMMON
done
run analyze analyze --out ../out
run crosscheck crosscheck --data ../data --out ../out --runs zeroshot linprobe ft_zs_s0 lpft_s0 wise_zs_s0_a0.50 wise_lp_s0_a0.50
# optional extra FT variant (random head), seed 0 only
run ft_rand_s0 ft --init random --seed 0 $FT $COMMON
run analyze_final analyze --out ../out
echo "ALL DONE" | tee -a ../logs/timeline.txt
