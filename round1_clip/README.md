# Does Robust Fine-Tuning Transfer Beyond CLIP?
### WiSE-FT and LP-FT under satellite distribution shift (FMoW-WILDS)

CS 670 final project by Parthav Elangovan (CLIP) and Arjun Sreedar (DINOv2).

WiSE-FT and LP-FT were shown to make fine-tuning more robust, mostly for CLIP on photo benchmarks such as ImageNet. We test whether they still help on **real geographic and temporal shift** (FMoW-WILDS satellite imagery), and whether they help a **self-supervised backbone with no zero-shot head** (DINOv2). We also look at *where* each method fails, by region, year and class.

This repository holds the **CLIP ViT-B/16 half**. The DINOv2 ViT-B/14 half lives in a separate repo; its headline numbers are quoted below for comparison.

## Setup

- **Data:** FMoW-WILDS v1.1, official splits. Train/ID images are from 2002–2012, OOD val from 2013–2015, and OOD test from 2016–2017. Each image has a region label.
- **Methods (CLIP):** zero-shot, linear probe (LP), full fine-tuning (FT, starting from the zero-shot head), LP-FT, and WiSE-FT swept over α ∈ {0, .2, .4, .5, .6, .8, 1}. WiSE-FT is run from two starting points: θ0 = zero-shot (the original WiSE-FT) and θ0 = LP (the setup that also works for DINOv2).
- **Training:** full train set (76,863 images), 5 epochs, AdamW, wd 0.1, cosine schedule, effective batch 128, **3 seeds**. The learning rate is picked per method on seed 0 using **ID val**, with the same grids as the DINOv2 half: FT {1e-5, 3e-5, 1e-4}, LP-FT {3e-6, 1e-5, 3e-5}, and 1e-4 added because 3e-5 sat on the grid's edge. **3e-5 won for every method** (table below).
- **Selection:** the LP weight decay and WiSE α are picked on **ID val**. The OOD-val choice of α is reported separately, and nothing is tuned on test.
- **Metrics:** ID test, OOD test, OOD worst-region (the WILDS metric, which excludes "Other"), worst year, and bootstrap 95% CIs.

## Results: CLIP ViT-B/16

Accuracy in %, mean ± std over 3 seeds (zero-shot and LP are deterministic).

| Method | ID test | OOD test | OOD worst region (Africa) | OOD worst year (2017) |
|---|---|---|---|---|
| Zero-shot | 21.1 | 23.4 | 18.1 *(Asia)* | 22.0 |
| Linear probe | 48.1 | 43.2 | 29.8 | 40.4 |
| FT (zero-shot head) | **67.5** ± 0.2 | **59.5** ± 0.2 | 37.5 ± 1.2 | 54.8 ± 0.2 |
| LP-FT | 66.7 ± 0.2 | 58.1 ± 0.3 | 36.6 ± 1.1 | 53.5 ± 0.6 |
| WiSE-FT, θ0 = LP, α = 0.8 (ID val) | 66.7 ± 0.1 | 59.3 ± 0.2 | **37.9** ± 0.8 | **54.9** ± 0.4 |
| WiSE-FT, θ0 = zero-shot, α = 1.0 (ID val) | = FT | = FT | = FT | = FT |
| *WiSE-FT, θ0 = zero-shot, α = 0.8 (OOD val, not the headline protocol)* | *67.4* | *60.7* | *38.2* | *56.2* |
| FT, random head | 65.8 ± 0.2 | 57.1 ± 0.5 | 35.1 ± 1.1 | 51.4 ± 0.5 |

### Learning-rate selection (seed 0, picked on ID val)

| Method | 3e-6 | 1e-5 | 3e-5 | 1e-4 |
|---|---|---|---|---|
| FT (zero-shot head) | – | 69.5 | **70.1** | 67.5 |
| LP-FT | 64.6 | 67.9 | **69.0** | 67.0 |
| FT (random head) | – | 64.6 | **66.4** | 61.7 |

ID-val accuracy is in %. Picking on OOD instead would have chosen 1e-5 for FT and LP-FT, which give 59.8 and 58.1 OOD on seed 0, against 59.3 and 57.8 at 3e-5. We keep the ID-val choice, since nothing is tuned on OOD. Full table: `report/lr_grid_seed0.csv`.

![WiSE-FT interpolation curve](report/figures/wise_curve.png)

**What it shows**
1. **LP-FT does not beat FT.** It is 0.8 points lower on ID and 1.4 lower on OOD, both larger than the seed std. The 0.9-point worst-region gap is within noise.
2. **WiSE-FT gives a real but small bulge from the LP start.** At α = 0.8 it keeps LP-FT's ID accuracy and adds +1.3 OOD and +1.2 worst-region. It still only ties plain FT.
3. **From the zero-shot start, the ID-val rule picks α = 1, so WiSE-FT reduces to plain FT.** The bulge is there (α = 0.8 gives +1.2 OOD), but only an OOD-val selection finds it.
4. **The text-derived head matters.** FT from a random head ends up 1.7 points lower on ID, 2.5 lower on OOD and 2.4 lower on worst region than FT from the zero-shot head, all beyond the seed std.

### Comparison with published numbers

Our zero-shot, LP and FT **ID** accuracies are within 1 point of the published CLIP ViT-B/16 numbers in FLYP (Goyal et al., CVPR 2023: 20.4 / 48.2 / 68.5). The worst-region numbers for zero-shot and LP are within 0.7 points of FLYP's.

The gaps, which we report rather than hide:
- Our FT worst-region is 1.7 points lower (37.5 vs. 39.2).
- Our LP-FT is 1.7 points lower on ID and 3.8 lower on worst-region (36.6 vs. 40.4).

FLYP tuned its recipes more broadly. The gap is **not the learning rate**: our lr grid picks the same 3e-5 for LP-FT, and no grid value beats FLYP's LP-FT numbers. The remaining recipe differences (epochs, weight decay, augmentation, the LP stage) are untested.

## Where the drift is (the TA's deep-dive request)

- **Region dominates.** FT loses 38 points on Africa (75.6 ID → 37.5 OOD) but only 3.4 on Europe (66.5 → 63.1). Africa makes up 2.1% of training images but 11.7% of OOD test images.
- **Label shift, not just appearance.** In training, Africa is 36% "place of worship". In the OOD test set, Africa is 26% "single-unit residential". African houses are classified correctly only 10–12% of the time under *every* method, and about 43% of them are predicted as place of worship. The same failure already shows in the frozen-feature linear probe, so fine-tuning does not create it.
- **Robust fine-tuning helps outside Africa, not in it.** On single-unit residential images outside Africa, accuracy rises from 41.7 (FT) to 45.3 (WiSE-FT zero-shot start, α = 0.8). In Africa it stays at 10–12%.
- **Year.** OOD accuracy for FT drops from 61.4 (2016) to 54.8 (2017). Arjun's DINOv2 analysis shows that most of the 2017 dip comes from Africa's share of images rising to 23.8% that year.

Tables: `report/africa_*.csv`, `report/by_region_id_vs_ood.csv`, `report/by_year_all_splits.csv`, `report/region_by_year_ood.csv`.

## CLIP vs. DINOv2

DINOv2 numbers are from Arjun's results. Both halves use the same protocol: 3 seeds, official splits, 5 epochs, effective batch 128, and lr picked per method on ID val from the same grids. Both sides picked lr 3e-5.

| | CLIP FT | CLIP LP-FT | CLIP WiSE (LP start) | DINOv2 FT | DINOv2 LP-FT | DINOv2 WiSE (LP start) |
|---|---|---|---|---|---|---|
| ID test | 67.5 | 66.7 | 66.7 (α .8) | 70.3 | 69.0 | 69.1 (α≈.9) |
| OOD test | 59.5 | 58.1 | 59.3 | 64.4 | 61.6 | 61.7 |
| Africa | 37.5 | 36.6 | 37.9 | 44.5 | 41.3 | 41.5 |
| Linear probe ID / OOD | 48.1 / 43.2 | | | 45.2 / 40.0 | | |

**Answer to the proposal's question:** on FMoW, robust fine-tuning helps **neither backbone beat plain FT**.
- **LP-FT** is below FT for both (−1.4 OOD for CLIP, −2.8 for DINOv2).
- **WiSE-FT** from the LP start recovers more for CLIP (+1.3 OOD over LP-FT) than for DINOv2 (+0.1). The weight-space bulge transfers only weakly to the self-supervised model.
- **Both backbones fail the same way on African residential buildings**, which points to the data (label shift) rather than to the pretraining objective.

## Repository layout

| Path | Contents |
|---|---|
| `clip_fmow/` | Pipeline: `clip_fmow.py` (prep / base / ft / wise / analyze), `run_full.sh`, usage README |
| `out/preds/` | Per-example predictions (`.npz`) for every run and α. Every number above is regenerated from these. |
| `out/results/` | Output of `clip_fmow.py analyze` |
| `clip_fmow/run_lr_grid.sh` | lr grid, extra seeds and parquet export (matches the DINOv2 protocol) |
| `report/` | LaTeX results section, figures, CSVs, `make_report_assets.py`, `reproducibility.md` |
| `logs/` | Logs from the full run |

Not tracked because they are too large: the dataset (~50 GB), image caches (~9 GB), checkpoints and the parquet predictions with logits. The parquet files are in `out/outputs/<run>/preds_<split>.parquet`, with `idx` (row in `rgb_metadata.csv`), `split`, `y`, `pred` and `logits[62]`, the same format as the DINOv2 half; `python clip_fmow/clip_fmow.py export` rebuilds them. Rebuild them with the commands in [`clip_fmow/README.md`](clip_fmow/README.md). The hardware, timings and exact settings are in [`report/reproducibility.md`](report/reproducibility.md). Everything ran on one RTX 5070 Laptop GPU (8 GB), and no compute fallbacks were needed.

## Limitations

- **Only the lr was tuned.** Epochs, weight decay and augmentation are fixed and shared by all methods.
- **Worst-region std is about 1 point.** Worst-region differences under about 2 points are within noise.
- **Bootstrap CIs cover seed 0 only.**
- **The α grid is coarse.**
- **Some per-class Africa numbers rest on 10–25 images.**

## References

Christie et al., *Functional Map of the World*, CVPR 2018 · Koh et al., *WILDS*, ICML 2021 · Kumar et al., *LP-FT*, ICLR 2022 · Oquab et al., *DINOv2*, TMLR 2024 · Radford et al., *CLIP*, ICML 2021 · Wortsman et al., *WiSE-FT*, CVPR 2022 · Goyal et al., *FLYP*, CVPR 2023
