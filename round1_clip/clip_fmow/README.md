# CLIP half: FMoW-WILDS (Parthav)

Backbone: OpenAI CLIP ViT-B/16 via `open_clip`. One script, five stages. Run on a Colab GPU (T4 works; A100 is much faster).

## Setup (Colab cell)
```
!pip install -q wilds open_clip_torch pandas matplotlib
!wget -q <this folder's clip_fmow.py>   # or upload it
```
Disk: FMoW-WILDS is ~50 GB; the eval caches add ~9 GB. If Colab disk is too small, use `--train_subset N` and keep everything on the VM disk, not Drive.

## Run order
```
python clip_fmow.py prep    --data /content/data --out /content/out --download --workers 2
python clip_fmow.py base    --data /content/data --out /content/out            # zero-shot + linear probe
for s in 0 1 2; do
  python clip_fmow.py ft --init zeroshot --seed $s --out /content/out --data /content/data   # standard FT (WiSE-FT convention: zero-shot head)
  python clip_fmow.py ft --init lp       --seed $s --out /content/out --data /content/data   # LP-FT
  python clip_fmow.py wise --init zeroshot --seed $s --alphas 0 0.2 0.4 0.5 0.6 0.8 1 --out /content/out
  python clip_fmow.py wise --init lp       --seed $s --alphas 0 0.2 0.4 0.5 0.6 0.8 1 --out /content/out
done
python clip_fmow.py analyze --out /content/out
```
Optional: `--init random` gives FT with a randomly initialised head (a third "standard FT" variant).

## Compute-fallbacks (from the proposal / TA comment)
- Too slow: `--train_subset 20000` (same OOD split structure), `--epochs 3`.
- OOM: `--bs 32 --accum 4` (effective batch stays 128).
- Fewer seeds: loop `0` only; analysis reports CIs by bootstrap either way.

## What each stage does
| Stage | Output |
|---|---|
| prep | uint8 224x224 memmap caches for id_val / id_test / val(OOD) / test(OOD) + region/year/label metadata |
| base | `zeroshot` and `linprobe` predictions; LP weight decay picked on **ID val only** |
| ft | `ft_zs_s*` or `lpft_s*`: AdamW lr 3e-5, wd 0.1, cosine, 5 epochs, final epoch kept |
| wise | `wise_zs_s*_a*` / `wise_lp_s*_a*`: weights (encoder + head) interpolated start -> FT endpoint |
| analyze | `out/results/`: `results.md`, `method_table.csv`, `wise_sweep.csv`, `wise_selected.csv`, `bootstrap_ci.csv`, `by_region.csv`, `by_year.csv`, `class_drop_worst_region.csv`, `top_confusions_worst_region.csv`, 3 PNG figures |

## Fixes made after the first real run (Dec 2026)
1. **QuickGELU**: `ViT-B-16` in open_clip ≥2 builds nn.GELU, but the OpenAI weights need QuickGELU, so the model is now `ViT-B-16-quickgelu`.
2. **pandas 2 + wilds 2.0.1**: FMoW timestamps failed to parse. `load_wilds` now parses them as ISO8601, which gives the same splits.
3. **Windows DataLoader workers**: the dataset wrappers moved to module level (`XY`), and `CachedSplit` opens its memmap lazily, so it no longer gets pickled into every worker.
4. **LP feature cache** is now named `feats_<subset|full>.pt`, so a dry-run cache is never reused by the full run.
5. **Grad accumulation**: leftover partial gradients are zeroed at the start of each epoch. A non-finite loss now aborts the run, and peak VRAM and epoch time are logged.
6. **analyze**: WiSE-FT now appears in the main table at the ID-val α (mean ± std over seeds, plus bootstrap CI). The breakdowns use the ID-val α, and results.md is written as UTF-8.
7. **New checks**: `wise --verify_endpoints` really interpolates at α=0 and α=1 and compares against the endpoints. The new `crosscheck` stage compares our metrics with WILDS `dataset.eval()`, using a torch_scatter-free patch.

Local Windows run: see `run_full.sh` and `../report/reproducibility.md`.

## Protocol notes (matches the proposal)
- Hyperparameters and alpha are chosen on ID val; alpha is also reported when chosen on OOD val. Nothing is tuned on OOD test.
- "Other" region is excluded from worst-region (same as the WILDS evaluator).
- The linear-probe starting point for CLIP (LP-FT, and WiSE-FT from the LP start) is the CLIP-with-LP-start variant the proposal asked for.
- Sanity check before trusting anything: zero-shot CLIP ViT-B/16 on FMoW should be low (roughly 20-30% range) and standard FT should reach ~high-50s ID with a visible ID-OOD gap, in line with the WILDS/WiSE-FT papers. If it is far off, check preprocessing and class prompts first (the proposal's own risk plan).
