#!/usr/bin/env bash
# Follow-up after the Prithvi run (2026-12-16): random-head FT underfits under the shared recipe because features
# are L2-normalized and a fresh nn.Linear head gives tiny logits. A fixed logit scale of 100 (CLIP's own
# temperature, also carried by the zero-shot head) removes the problem. Seeds 1-2 for Prithvi at its chosen
# ft_rand lr (seed 0 was run as a diagnostic), plus one CLIP seed-0 check at CLIP's chosen lr.
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
FTA="--bs 16 --accum 8 --epochs 5 --wd 0.1 --warmup 300 --logit_scale 100 --workers 4 --data ../data"
TL=../logs/prithvi/timeline.txt
r() { local log=$1; shift; echo "$(date '+%F %T') START $*" >> $TL; $PY -u clip_fmow.py "$@" > $log 2>&1; echo "$(date '+%F %T') END ls100 $log exit=$?" >> $TL; }
for s in 1 2; do
  r ../logs/prithvi/ft_rand_lr1e-04_ls100_s$s.log ft --init random --seed $s --lr 1e-4 --suffix _lr1e-04_ls100 $FTA \
    --backbone prithvi --out ../out_prithvi --cache_dir ../out/cache
done
r ../logs/ft_rand_ls100_s0.log ft --init random --seed 0 --lr 3e-5 --suffix _ls100 $FTA --out ../out
echo "$(date '+%F %T') LS100 ALL DONE" >> $TL
