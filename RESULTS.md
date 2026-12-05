# DINOv2 ViT-B/14 on FMoW-WILDS: results and drift analysis

Status 2026-12-05: **all DINOv2 runs are done. The CLIP half (Parthav) is done too, and the cross-backbone comparison is below.**

Where the runs came from (Kaggle T4 x2, kernels cs670-run2..5):
- run2: lr grids, seed 0
- run3: FT seeds 1–2
- run4: LP-FT lr 1e-4 seeds 0–2, plus WiSE on them
- run5: LP-FT lr 3e-5 seeds 1–2, plus WiSE on them

Tables and figures are in `results/analysis/` and per-run configs/metrics in `results/runs/`.
Per-example predictions (648 MB) are kept off git. Regenerate the analysis with:
`python -m rft.analysis --outputs <outputs> --data_dir <compact data> --out <dir>`.

Protocol:
- Full train set (76,863 images), 5 epochs, effective batch 128, AMP.
- lr is chosen on seed 0 using id_val, then all 3 seeds at that lr are averaged.
- WiSE α is chosen on id_val. Nothing is tuned on OOD.
- Worst region excludes "Other", which has only 4 OOD images.

## Headline numbers (accuracy %, mean ± std over 3 seeds)

| Method | lr | ID test | OOD test | Worst region (Africa) | Worst year (2017) | ID−OOD gap |
|---|---|---|---|---|---|---|
| LP (frozen, 1 run, deterministic) | C=0.01 | 45.2 | 40.0 | 24.9 | 37.2 | 5.2 |
| **FT** | 3e-5 | **70.3 ± 0.5** | **64.4 ± 0.3** | **44.5 ± 0.8** | **59.5** | 5.9 |
| LP-FT | 3e-5 | 69.0 ± 0.3 | 61.6 ± 0.3 | 41.3 ± 0.8 | 56.9 | 7.4 |
| WiSE-FT (θ0 = LP, θ1 = LP-FT), α on id_val | 0.9/1.0/0.9 | 69.1 ± 0.2 | 61.7 ± 0.2 | 41.5 ± 0.8 | 57.2 | 7.4 |

lr grids on seed 0 (id_val accuracy):

| Method | 3e-6 | 1e-5 | 3e-5 | 1e-4 |
|---|---|---|---|---|
| FT | — | 70.3 | **71.7** | 69.3 |
| LP-FT | 63.2 | 67.5 | **69.9** | 69.1 |

Both peaks are inside their grids.

WiSE curve (θ1 = LP-FT 3e-5, mean of 3 seeds). α=0 is the linear probe, α=1 is LP-FT.

| α | 0 | 0.3 | 0.5 | 0.7 | 0.8 | **0.9** | 1.0 |
|---|---|---|---|---|---|---|---|
| ID test | 45.2 | 56.1 | 62.8 | 67.3 | 68.5 | **69.1** | 69.0 |
| OOD test | 40.0 | 50.4 | 56.8 | 60.6 | 61.4 | **61.8** | 61.6 |
| Africa | 24.9 | 32.7 | 37.3 | 40.1 | 41.0 | **41.5** | 41.3 |

The chosen α is 0.9 on id_val for seeds 0 and 2, 1.0 for seed 1, and 0.9 on OOD val for all three.

Side result: with the weaker LP-FT run (lr 1e-4, OOD 59.5), WiSE at α=0.7 adds +2.1 OOD and +1.5 ID.
WiSE helps a poor endpoint and does nothing for a well-tuned one.

## CLIP vs DINOv2 (the "beyond CLIP" question)

The CLIP ViT-B/16 half is Parthav's (repo Asphar0057/cs670-robust-finetuning-fmow, commit d8fedc9). His predictions and tables are copied to `results/clip/`, and the cross-backbone tables and figures are in `results/cross_backbone/`.

OOD test accuracy (%), mean of 3 seeds unless noted:

| Method | CLIP ViT-B/16 | DINOv2 ViT-B/14 |
|---|---|---|
| Zero-shot | 23.4 | — |
| LP | 43.2 | 40.0 |
| FT | 59.5 (zero-shot head) / 57.4 (random head, 1 seed) | 64.4 (random head) |
| LP-FT | 58.1 | 61.6 |
| WiSE-FT, LP start, α on id_val (α grid {0,.2,.4,.5,.6,.8,1}) | 59.3 (α=0.8) | 61.6 (α=1.0) |
| WiSE-FT, zero-shot start, α on OOD val | 60.7 (α=0.8) | — |
| Worst region (Africa), FT | 37.5 | 44.5 |
| ID−OOD gap, FT | 8.0 | 5.9 |

- **The answer is the same on both backbones: robust fine-tuning does not beat plain FT here.**
  - LP-FT is below FT by 1.4 points (CLIP) and 2.8 points (DINOv2).
  - WiSE-FT recovers about 1.2 points over LP-FT on CLIP and nothing on DINOv2, and never passes FT.
  - CLIP's best number (60.7) chooses α on OOD val, so it is not a clean headline.
- **Why: neither backbone starts strong on satellite images.**
  - Zero-shot CLIP gets 21–23%, and the frozen linear probes are 43% (CLIP) and 40% (DINOv2).
  - LP-FT and WiSE-FT assume pretrained features that are worth protecting. That holds for CLIP on natural-image shifts, which is the setting of the original papers, but not for either model on FMoW.
- **DINOv2 adapts better.** It is 3 points behind CLIP frozen and 5 points ahead after FT (7 on Africa), with a smaller ID−OOD gap. This comparison is confounded by recipe differences (see caveats).
- **The same Africa failure appears on both backbones.** Both frozen probes send about half of Africa's single-unit residential OOD images to place of worship.

| OOD test | CLIP LP | DINOv2 LP | CLIP FT | DINOv2 FT |
|---|---|---|---|---|
| Africa single-unit residential → place of worship | 53.7% | 52.8% | 43.3% | 37.7% |
| Africa single-unit residential accuracy | 11.5% | 5.0% | 10.4% | 21.3% |

Two backbones trained very differently make the same error at the same rate. That points to the training labels, not the backbone: 36% of Africa's training images are place of worship, and only 53 are single-unit residential. It is not purely a regional prior, though: DINOv2's probe also sends 31% of non-African single-unit residential images to place of worship.

## Findings about the methods

1. **Robust fine-tuning does not help DINOv2 here.**
   - Plain FT beats LP-FT by 2.8 OOD and 3.2 on Africa, with seed std ≤ 0.8.
   - WiSE-FT on the selected LP-FT adds +0.1 OOD, which is within noise. The best α is about 0.9, nearly the fine-tuned end.
2. **Likely reason: the starting point is weak.**
   - Frozen DINOv2 features give 45% ID / 40% OOD on FMoW, against 70/64 after fine-tuning.
   - LP-FT and WiSE-FT are built to protect good pretrained features from being distorted. Here the features are not good for satellite imagery, so there is little to protect, and interpolating toward them costs accuracy.
   - The proposal expected the methods to help CLIP. On FMoW they don't help CLIP either (see the CLIP vs DINOv2 section).
3. **Fine-tuning does not close the shift gap.**
   - The ID→OOD gap is 5.2 (LP), 5.9 (FT) and 7.4 (LP-FT/WiSE).
   - FT lifts everything by about 25 points but keeps a gap of the same size.

## Drift analysis (TA request: which years/regions/classes drift most, and why)

Numbers are FT unless stated. Per-group tables use seed 0 of each method.

### Region: Africa is the drift

Columns are ID test → OOD test.

| Region | LP | FT | LP-FT | train imgs | OOD imgs |
|---|---|---|---|---|---|
| Europe | 42.1 → 40.2 | 69.7 → 67.3 | 68.4 → 65.4 | 34,816 | 5,858 |
| Americas | 46.6 → 41.4 | 71.6 → 66.4 | 69.9 → 63.7 | 20,973 | 8,024 |
| Asia | 47.5 → 44.6 | 70.7 → 67.0 | 68.1 → 63.4 | 17,809 | 4,963 |
| Oceania | 55.5 → 46.5 | 83.5 → 72.7 | 81.2 → 68.5 | 1,641 | 666 |
| **Africa** | 60.3 → 24.9 | 80.4 → 45.4 | 74.2 → 41.1 | 1,582 | 2,593 |

- **Africa loses about 35 points under every method.** FT raises Africa's level but not its drop.
- **Africa is 2.1% of training data but 11.7% of OOD test.** The test set has 12× as many Africa images as id_test.
- **The well-covered regions barely drift:** Europe −2.4 and Asia −3.7.

### Year: the 2017 drop is mostly Africa, not time

| Year | 2013 | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|---|
| FT accuracy | 71.3 | 72.4 | 69.6 | 66.3 | 59.5 |
| Africa share of images | 2.2% | 3.5% | 5.1% | 7.1% | **23.8%** |
| FT accuracy excluding Africa | 71.7 | 73.2 | 70.0 | 67.6 | 65.3 |
| FT accuracy on Africa | 55.4 | 49.8 | 63.9 | 49.0 | 41.0 |
| Residential share of images | 3.8% | 4.4% | 3.7% | 4.6% | 12.4% |

- **Most of the 2017 drop is Africa.** Without Africa, accuracy falls only 6 points from 2014 to 2017; with Africa, it falls 13.
- **2017's images are a different mix:** 24% Africa and 12% residential.
- **Within the ID years, accuracy follows training volume.** 2002–2008 have 1.3–2.8k training images per year and FT gets about 58–67%. 2010–2012 have 16–21k per year and FT gets 72–75%.

### Class: residential buildings in Africa

- **Biggest class drops (FT, ID → OOD):**
  - multi-unit residential 69.3 → 27.5
  - single-unit residential 68.5 → 31.4
  - oil/gas facility 83.0 → 49.6
  - flooded road 59.8 → 31.1
  - construction site 29.5 → 9.8
- **Three classes get easier OOD:** shipyard, solar farm and port. These are classes whose appearance is uniform worldwide.
- **Two residential classes dominate Africa's OOD images.** They are 955 of Africa's 2,593 OOD images (37%), but training has only 53 single-unit and 37 multi-unit residential images from Africa.
  - FT reaches 22% on each (LP: 5% and 8%).
  - Residential errors are about 53% of all FT errors on Africa.
- **The top confusion that grows under shift:** single-unit residential is predicted as place of worship 8.9% of the time ID and 29.2% OOD (286 images). Multi-unit residential follows the same pattern, 8.5% → 24.0%.
  - Africa's training data has 574 place-of-worship images and only 90 residential ones.
  - Likely reason: the model learned "dense African buildings → place of worship" from that imbalance.
  - This is a hypothesis. A check that could test it: look at the place-of-worship predictions on African residential images.

### Label shift vs appearance shift (reweighting)

We reweight OOD accuracy to the training class mix and/or the training region mix. "Explained by mix" is the part of the drop that disappears after reweighting; the rest is change in appearance within the same groups.

| Method | Total drop | Explained by class mix | Explained by region mix | Explained by class × region | Remaining (appearance), 95% CI |
|---|---|---|---|---|---|
| LP | 5.2 | −0.6 | 1.4 | 1.0 | 4.2 (3.2–5.3) |
| FT | 6.4 | 0.3 | 2.2 | 2.3 | 4.0 (2.9–4.9) |
| LP-FT | 7.5 | 0.3 | 2.5 | 2.8 | 4.5 (3.4–5.4) |

- **Two-thirds of the drop is appearance change.** About 4 points remain after matching both class and region: images of the same class in the same region look different OOD.
- **The changed mix explains about a third**, almost all of it from the region mix (more Africa).
- **Year cannot be reweighted:** OOD years have no training images, so there is no training year mix to match.

## Caveats

- Per-group tables use seed 0 of each method. The headline numbers use 3 seeds.
- Small cells are noisy, e.g. Africa × airport has 58 OOD images. Treat class × region numbers as indicative and quote the bootstrap CIs from the CSVs.
- The JPEG re-encoding to 224 px q95 differs from the official files by about 1.9/255 mean absolute difference. It is applied to all methods alike.
- The LP-FT paper's FMoW numbers are not comparable: they use a different split and a ResNet-50. Compare to WiSE-FT Table 6 (CLIP on WILDS-FMoW) instead.
- **CLIP vs DINOv2 recipe differences.** Each method comparison within a backbone is clean. The comparison across backbones is not, because of these differences:
  - **FT head start:** CLIP FT starts from the zero-shot text head. DINOv2 has no text head and starts from a random one; CLIP's random-head FT is 1 seed.
  - **Augmentation:** CLIP uses RandomResizedCrop(0.5–1) plus flip; DINOv2 uses flip only.
  - **Feature normalisation:** CLIP L2-normalises features before the head; DINOv2 does not.
  - **Linear probe:** CLIP uses L-BFGS with a wd grid on L2-normalised features; DINOv2 uses sklearn with a C grid on standardised features. Both are tuned on id_val.
  - **Learning rate:** CLIP's lr was fixed at 3e-5. DINOv2's lr was swept, but 3e-5 won for both FT and LP-FT, so the reported runs use the same recipe.
  - **Checkpoint:** DINOv2 keeps the best epoch on id_val, which was epoch 5 in every run, the same as CLIP's last-epoch rule.
  - **Smaller differences:** fp16 vs bf16, micro-batch 32 vs 16 (both at effective batch 128), and our JPEG re-encoding.
  - A DINOv2 FT run with CLIP's augmentation and normalisation would remove most of the confound. We decided not to run it.
