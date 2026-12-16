# Satellite-pretrained backbones, second shift benchmark, Africa fix — design (2026-12-15)

## Why

The professor asked why we didn't use a foundation model pretrained on satellite imagery. The current report's
main explanation for "robust FT (LP-FT, WiSE-FT) never beats plain FT on FMoW" is that neither CLIP nor DINOv2
starts with features worth protecting on satellite images. This round turns that hypothesis into a measured
result and answers the professor in one design:

1. **Pretraining-data axis.** Same architecture, different pretraining data, one matched recipe.
2. **Main figure.** Frozen-feature quality (LP OOD accuracy) vs robust-FT gain (best of LP-FT / WiSE minus FT),
   one point per backbone (new ones + the two existing ViT-B runs). The hypothesis predicts a positive trend.
3. **Second dataset.** A shift with no Africa-style label imbalance (cross-dataset scene classification), to test
   whether the conclusions are FMoW-specific.
4. **Causal test of the Africa diagnosis.** Region x class reweighted FT.
5. **Mechanism (if budget allows).** Feature distortion: CKA between pretrained and fine-tuned features, ID vs OOD.

**Headline claim to test:** for geographic shift, pretraining data matters more than the robust-FT method.
WILDS FMoW leaderboard (ranked by OOD test worst-region acc, mean (std) over 3 seeds; foundation-model entries are
asterisked for extra pretraining data): Latent Domain Modeling, CLIP-L/14@336 + GeoCLIP, 55.7 / avg 66.6; AutoFT
CLIP-L/14@336 51.8 / 68.2; Freeze-Embed CLIP-L/14 50.3 / 68.3; Model Soups CLIP-L 47.6 / 69.5; ERM CLIP-L 46.1 /
66.9; ERM DenseNet121 31.3 / 52.7. Our DINOv2 ViT-B FT: 44.5 / 64.4. The report places every new run in this table.

**Guardrails (non-negotiable):**
- No reuse of old artifacts (features, logits, heads, predictions) for any new claim. Every new number comes from a
  fresh run of the new code, recorded in its own run.json with config and code commit.
- **Pipeline anchor:** our `clip_vitl14` ERM (FT from the zero-shot head and random-head FT) must land within ~2
  points of the leaderboard's ERM CLIP ViT-L (46.1 worst-region / 66.9 OOD avg). If it misses, stop and debug
  before trusting any satellite result.
- All headline numbers are computed with the official WILDS evaluator (`dataset.eval()` semantics via Parthav's
  `clip_fmow.py crosscheck` path, worst region excludes Other) and cross-checked against `rft.metrics`.

Deadline: report due 2026-12-18. Compute: the user's Kaggle account only (30 GPU-session-hours/week, T4 x2,
12 h per session). Colab is broken.

## Backbones (all new runs)

| key | weights | pretraining data | input | loader |
|---|---|---|---|---|
| `dinov3_vitl16_web` | timm `vit_large_patch16_dinov3.lvd1689m` | 1.7B web images | 224, timm mean/std | timm |
| `dinov3_vitl16_sat` | timm `vit_large_patch16_dinov3.sat493m` | 493M Maxar RGB tiles, 0.6 m | 224, mean (0.430,0.411,0.296) std (0.213,0.156,0.143) | timm |
| `satlas_swinv2b` | torchgeo `Swin_V2_B_Weights.NAIP_RGB_SI_SATLAS` | US-only NAIP aerial, 1 m, 2011–2020 | **256** (224 compact images resized up; Swin-v2 window 8), x/255, no mean/std | torchgeo / torchvision |
| `prithvi_eo2_300m` | HF `ibm-nasa-geospatial/Prithvi-EO-2.0-300M` | global HLS, 6 bands, 30 m | 224, RGB into the B/G/R band slots, NIR/SWIR1/SWIR2 = 0 (after normalisation, i.e. the band mean), T=1 | terratorch or the repo's `prithvi_mae.py` |
| `clip_vitl14` | OpenAI CLIP ViT-L/14 (timm `vit_large_patch14_clip_224.openai` + open_clip text tower) | 400M web image-text pairs | 224, CLIP mean/std | timm + open_clip |
| `skyclip_vitl14` | SkyCLIP `SkyCLIP_ViT_L14_top30pct_filtered_by_CLIP_laion_RS` (OpenCLIP zip from the SkyScript S3) | OpenAI CLIP-L/14 continued on SkyScript (GEE imagery + OSM tags) | 224, CLIP mean/std | open_clip (image + text tower) |

Why SkyCLIP and not RemoteCLIP / GeoRSCLIP: GeoRSCLIP's RS5M contains 727K captioned fMoW train images
(direct contamination); RemoteCLIP trained on UC Merced (our cross-dataset test set) and probably AID via RSICD.
SkyCLIP's paper uses fMoW, AID, NWPU and PatternNet as unseen zero-shot tests.

Report notes (one line each, not caveat lists): DINOv3-sat's Maxar imagery may overlap fMoW scenes (same provider,
unlabelled, uncheckable); Satlas is a Swin, not a ViT; Prithvi gets 3 of its 6 bands at ~50x finer GSD — that
mismatch is the point of including it.

## Matched recipe (every new run, both datasets)

Parthav's CLIP recipe, so every new number is comparable with every other new number:
- AdamW, lr 3e-5, wd 0.1, 300 warmup steps then cosine, effective batch 128, 5 epochs, grad clip 1.0, AMP
  (bf16 if supported, else fp16), keep the last epoch.
- Train aug: RandomResizedCrop(input size, scale 0.5–1) + horizontal flip. Eval: resize + center crop.
- Features are L2-normalised before the head (`feat_norm=True`) for every backbone, except in random-head FT.
- Random-head FT (`--method ft`, incl. the Africa `_rwrc` run) uses no feature normalisation (`ft_feat_norm: false`;
  standard ERM as in WILDS, LP-FT and our DINOv2 runs). With it, at lr 3e-5 a random head on unit-norm features can
  barely grow its logits: satA's DINOv3 FT loss started at 4.127 = ln 62 and was still ~3.3 at epoch 3 of 5, ending
  ~7 points below LP-FT on id_val. LP, LP-FT, WiSE and `ft_zs` keep `feat_norm` (their heads start at a fitted
  scale). The fixed runs are named `..._nfn` so they never collide with the broken satA runs (decided 2026-12-16).
- LP: L-BFGS multinomial logistic regression on L2-normalised frozen features of the full train split,
  300 iters, zero init, wd in {0, 1e-7, 1e-6, 1e-5, 1e-4} chosen on id_val. This head is the LP-FT init and WiSE θ0.
- WiSE α grid {0, 0.2, 0.4, 0.5, 0.6, 0.8, 1}; α chosen on id_val (headline), OOD-val α reported separately.
  θ0 = pretrained encoder + LP head, θ1 = LP-FT. For the two CLIP models also θ0 = zero-shot model, θ1 = FT from
  the zero-shot head (`ft_zs`), the original WiSE-FT setting.
- 1 seed (seed 0). Justification: 3-seed std on the existing runs was ≤ 0.8 points.
- No lr sweep (equal budget across backbones). Nothing tuned on OOD.
- Feature = pooled embedding: DINOv3 mean of patch tokens after the final norm, CLS + 4 register tokens excluded
  (timm Eva `global_pool='avg'`, `use_fc_norm=False`), input 224 — decided 2026-12-15 from a diagnostic on id_val only
  (LP on L2-normalised features, 3k train / 1k id_val: sat CLS 31.2 -> patch mean 37.3, web 42.9 -> 41.8, within
  noise) and applied identically to both DINOv3 models; CLIP/SkyCLIP
  projected image embedding; Satlas global-average-pooled last stage; Prithvi mean of encoder tokens.
- Zero-shot prompts for CLIP/SkyCLIP: Parthav's FMoW prompt templates/classnames (results/clip, his repo), same
  for both models.

The old ViT-B runs stay as they are (they used a different DINOv2 recipe); the main figure marks them as such.

## Experiments, priority order

Costs are estimates from FLOPs relative to the measured DINOv2 ViT-B/14 T4 speed (~100 img/s train per GPU);
Session 0 replaces them with measured numbers. 1 GPU-hour = half a T4 x2 session-hour.

**P0 — Session 0 (≈0.5 session-h).** Every backbone: build, load weights, 20 train steps at micro-batch 32 (fall
back to 16 + grad checkpointing on OOM), eval 500 images; log img/s and peak memory; zero-shot head builds for
both CLIPs. Recompute the budget table; drop from the bottom of the priority list if it doesn't fit.

**P1 — FMoW, pretraining-data comparison + headline (≈53 GPU-h).**
- Headline: DINOv3-sat FT and DINOv3-sat's best robust variant (LP-FT or WiSE, chosen on id_val) get seeds 1 and 2
  as well (3 seeds total), reported as mean (std) in leaderboard format.
- DINOv3 web, DINOv3 sat, Satlas, CLIP-L, SkyCLIP: LP, FT, LP-FT, WiSE (LP start). CLIPs add zero-shot, ft_zs,
  WiSE (zero-shot start).
- Prithvi: LP, FT only.
- Metrics as now: ID test, OOD test, worst region (excl. Other), worst year, per-region/year/class tables via
  `rft.analysis`, plus the Africa single-unit residential → place-of-worship diagnostic for each backbone.

**P2 (≈3 GPU-h).**
- Africa fix (below).

**P3 (if quota left).**
- Cross-dataset for DINOv3 web vs sat: train on NWPU-RESISC45 (official-style 80/20 split, fixed seed; 20% =
  id_test, 10% of train held out as id_val), test on AID, UC Merced, PatternNet, WHU-RS19 restricted to classes
  that map one-to-one onto an NWPU class (hand-built mapping committed as a CSV; argmax over all 45 NWPU classes).
  Methods LP, FT, LP-FT, WiSE. Metrics: per-target accuracy, mean, worst target.
- Africa fix (P2): FT on the backbone with the best P1 OOD accuracy, loss weighted by inverse train frequency of
  (region, class) cells (clipped at 10x, normalised to mean 1). Compare Africa accuracy, Africa residential →
  place-of-worship rate, OOD avg, worst region against that backbone's plain FT.

- Cross-dataset for CLIP-L vs SkyCLIP and Satlas; CKA (linear, 5k images per split)
between pretrained and FT/LP-FT features on id_test vs OOD test, every backbone.

Session plan: Session A = P1 DINOv3 pair + Satlas + Prithvi; Session B = P1 CLIP pair + DINOv3-sat extra seeds;
Session C = P2, then P3 while quota lasts. If Session 0 speeds are worse than estimated, drop P3, then Prithvi,
before anything on the headline path. Budget ≈ 27 of the 30 weekly session-hours.
Both T4s busy at all times (one job per GPU, `rft.sweep` deadline logic).

## Data

- FMoW: the existing compact dataset (unchanged), so new and old numbers share splits and JPEG encoding.
- Cross-dataset: Kaggle datasets `happyyang/nwpu-data-set`, `jiayuanchengala/aid-scene-classification-datasets`,
  `abdulhasibuddin/uc-merced-land-use-dataset`, `abidhasanrafi/patternnet`, `reashavde/whu-rs19`, attached as
  kernel inputs. A prep step verifies image counts (31,500 / 10,000 / 2,100 / 30,400 / 1,005) and fails loudly
  otherwise; images resized to 256 and center-cropped to 224 at load (same as FMoW compact).

## Code changes (existing patterns; no refactors)

- `rft/models.py`: registry entries for the six backbones; non-timm loaders (torchgeo Satlas, Prithvi, open_clip
  SkyCLIP) wrapped to the same `backbone(x) -> pooled feature` interface; per-backbone input size and norm stats.
- Recipe switches in `finetune.py` / configs: RRC aug, `feat_norm`, keep-last; new YAML per backbone.
- `linear_probe.py`: L-BFGS L2-normalised LP option (Parthav's definition).
- Zero-shot head builder for open_clip models (Parthav's prompts) → existing `save_head` format.
- `rft/data.py`: cross-dataset loader + class-mapping CSV; reweighted loss option in `finetune.py`.
- `rft/cka.py` (P3).
- `rft/analysis.py` / `cross_backbone.py`: new backbones in tables; main scatter figure; cross-dataset table.
- `scripts/make_notebooks.py` / `kaggle_api.py`: Session 0/A/B/C stages, dataset inputs.
- Tests: tiny synthetic backbones for each loader path (no downloads in tests), recipe switches, mapping CSV
  completeness, reweighting weights, LP option; existing tests stay green.

## Verification before launch

Local Mac: full test suite; one-batch forward/backward with real weights for every backbone on MPS; LP on a
1k-image subset. Kaggle Session 0 must pass for every backbone before Session A is launched.

## Out of scope

More seeds, lr sweeps, higher-resolution FMoW, GeoRSCLIP/RemoteCLIP, multi-spectral FMoW, rerunning old ViT-B runs.
