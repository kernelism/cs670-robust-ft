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

## Third backbone: Prithvi-EO-2.0-100M-TL (`--backbone prithvi`)
A geospatial foundation model from IBM/NASA: a ViT-B/16 encoder (86M parameters), MAE-pretrained on multispectral Harmonized Landsat-Sentinel (HLS) imagery at 30 m. Weights come from the Hugging Face repo `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` on first use. The model code `prithvi_mae.py` is copied from that repo (Apache 2.0).

Adapting it to FMoW (how `PrithviVisual` in `clip_fmow.py` does it):
- **Bands.** FMoW is RGB only. The normalized R/G/B images go into Prithvi's red (B04), green (B03) and blue (B02) inputs. Its three NIR/SWIR inputs (B05–B07) are set to 0, which is the pretraining band mean after normalization. No time or location coordinates are passed.
- **Feature.** The feature is the mean of the final patch tokens, which is standard for MAE encoders. It is standardized per dimension using fixed train-set statistics (`<out>/prithvi_feat_stats.pt`, written by `base`), and then L2-normalized like CLIP's. Without standardization, the anisotropic MAE features (mean cosine to the mean feature is 0.92) leave the linear probe badly conditioned: 23.5% vs. 30.9% ID val. The MAE paper adds a non-affine BatchNorm before the linear head for the same reason. The statistics are buffers: frozen during FT and identical at both WiSE endpoints.
- **Methods.** Prithvi has no text tower, so there is no zero-shot head (`--init zeroshot` is refused). FT means FT from a random head (`ft_rand`), plus LP-FT, plus WiSE-FT from the LP start. This is the same set as the DINOv2 half.
- **LP weight decay.** The grid is {0, 1e-7, 1e-6, 1e-5, 1e-4}, extended by 10× if the best value sits on the upper edge. CLIP picked 1e-7 and Prithvi picked 1e-7, so the extension never triggered.

```
bash clip_fmow/run_prithvi_supervised.sh   # base, lr grids (seed 0, ID val), 3 seeds, WiSE (LP start), analyze, export
.venv/Scripts/python report/make_prithvi_assets.py --out out_prithvi --cache out/cache --data data --report report
```
Outputs go to `out_prithvi/`, logs to `logs/prithvi/`, and report tables and figures to `report/prithvi/`. The image caches are shared with the CLIP run (`--cache_dir out/cache`).
