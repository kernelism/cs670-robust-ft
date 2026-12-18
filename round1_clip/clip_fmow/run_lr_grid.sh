#!/usr/bin/env bash
# Follow-up run matching the DINOv2 protocol (Arjun's request, Dec 2026):
#   lr grids picked on seed 0 / ID val:  FT {1e-5, 3e-5, 1e-4},  LP-FT {3e-6, 1e-5, 3e-5}
#   (grid extended one step if the best lr sits on an edge), then 3 seeds at the chosen lr,
#   WiSE-FT from both starts at the chosen lr, then export of every run to parquet.
# Methods tuned: ft_zs (FT from zero-shot head), lpft (LP-FT), ft_rand (FT from random head).
# The existing lr 3e-5 runs keep their original names; other lrs get a suffix like _lr1e-05.
# Usage (from the project root):  bash clip_fmow/run_lr_grid.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
COMMON="--data ../data --out ../out --workers 4"
FTA="--bs 16 --accum 8 --epochs 5 --wd 0.1 --warmup 300"
ALPHAS="0 0.2 0.4 0.5 0.6 0.8 1"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore::UserWarning
mkdir -p ../logs
TL=../logs/timeline_lrgrid.txt

run() {   # run <logname> <args...>   (skips if the log already ends with a finished eval)
  local log=../logs/$1.log; shift
  if [ -f "$log" ] && grep -q '^\[.*\] id_val=' "$log"; then echo "skip $log (done)" | tee -a $TL >&2; return; fi
  echo "$(date '+%F %T') START $*" | tee -a $TL >&2
  local t0=$(date +%s)
  $PY -u clip_fmow.py "$@" > "$log" 2>&1
  echo "$(date '+%F %T') END   $* ($(( $(date +%s) - t0 ))s)" | tee -a $TL >&2
}
sfx() { [ "$1" = "3e-05" ] && echo "" || echo "_lr$1"; }          # run-name suffix for an lr
init_of() { case $1 in ft_zs) echo zeroshot;; lpft) echo lp;; ft_rand) echo random;; esac; }
idval() {  # idval <run>  -> ID-val accuracy from saved preds
  $PY - "$1" <<'EOF'
import sys, numpy as np
p = np.load(f"../out/preds/{sys.argv[1]}.npz"); y = np.load("../out/cache/id_val_meta.npz")["y"]
print(f"{(p['id_val'] == y).mean():.5f}")
EOF
}
ft_run() {  # ft_run <method> <lr> <seed>
  local m=$1 lr=$2 s=$3 S; S=$(sfx $lr)
  run "lrgrid_${m}${S}_s$s" ft --init $(init_of $m) --seed $s --lr $lr --suffix "$S" $FTA $COMMON
}
pick() {   # pick <method> <lr...>  -> best lr on seed-0 ID val (ties -> first listed)
  local m=$1; shift; local best="" bacc=-1
  for lr in "$@"; do
    local acc; acc=$(idval "${m}$(sfx $lr)_s0")
    echo "  $m lr=$lr id_val=$acc" | tee -a $TL >&2
    if $PY -c "import sys; sys.exit(0 if $acc > $bacc else 1)"; then best=$lr; bacc=$acc; fi
  done
  echo $best
}
step_up() { case $1 in 1e-06) echo 3e-06;; 3e-06) echo 1e-05;; 1e-05) echo 3e-05;; 3e-05) echo 1e-04;; 1e-04) echo 3e-04;; esac; }
step_dn() { case $1 in 3e-06) echo 1e-06;; 1e-05) echo 3e-06;; 3e-05) echo 1e-05;; 1e-04) echo 3e-05;; esac; }
tune() {   # tune <method> <grid...> : run grid, extend at edges once, echo chosen lr
  local m=$1; shift; local grid=("$@")
  for lr in "${grid[@]}"; do ft_run $m $lr 0; done
  local best; best=$(pick $m "${grid[@]}")
  if [ "$best" = "${grid[-1]}" ]; then
    local up; up=$(step_up $best)
    echo "  $m: best at upper edge, extending to $up" | tee -a $TL >&2
    ft_run $m $up 0; grid+=("$up"); best=$(pick $m "${grid[@]}")
  elif [ "$best" = "${grid[0]}" ]; then
    local dn; dn=$(step_dn $best)
    echo "  $m: best at lower edge, extending to $dn" | tee -a $TL >&2
    ft_run $m $dn 0; grid=("$dn" "${grid[@]}"); best=$(pick $m "${grid[@]}")
  fi
  echo "$(date '+%F %T') CHOSEN $m lr=$best" | tee -a $TL >&2
  echo $best
}

LR_FTZS=$(tune ft_zs 1e-05 3e-05 1e-04)
LR_LPFT=$(tune lpft 3e-06 1e-05 3e-05)
LR_RAND=$(tune ft_rand 1e-05 3e-05 1e-04)
printf '{"ft_zs": "%s", "lpft": "%s", "ft_rand": "%s"}\n' $LR_FTZS $LR_LPFT $LR_RAND > ../out/lr_chosen.json

for s in 1 2; do
  ft_run ft_zs $LR_FTZS $s
  ft_run lpft  $LR_LPFT $s
  ft_run ft_rand $LR_RAND $s
done
# WiSE at the chosen lr (already done for lr 3e-5 by run_full.sh)
for s in 0 1 2; do
  if [ "$LR_FTZS" != "3e-05" ]; then run "wise_zs$(sfx $LR_FTZS)_s$s" wise --init zeroshot --seed $s --suffix "$(sfx $LR_FTZS)" --alphas $ALPHAS $COMMON; fi
  if [ "$LR_LPFT" != "3e-05" ]; then run "wise_lp$(sfx $LR_LPFT)_s$s" wise --init lp --seed $s --suffix "$(sfx $LR_LPFT)" --alphas $ALPHAS $COMMON; fi
done
run export_all export $COMMON
echo "$(date '+%F %T') ALL DONE" | tee -a $TL
