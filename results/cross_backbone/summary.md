# Cross-backbone summary (CLIP ViT-B/16 vs DINOv2 ViT-B/14, FMoW-WILDS)

Accuracy in %, seed mean ± std (3 seeds unless noted). ID = id_test, OOD = test. Worst region over OOD test excluding Other. WiSE α picked per seed by ID val on {0, .2, .4, .5, .6, .8, 1} for both backbones.

**Alignment check.** CLIP npz predictions were matched to metadata rows of each split sorted by idx. Across 51 CLIP runs × (4 split accuracies, worst region, worst year), the largest difference from the teammate's per_run.csv is 0.00e+00 points, and every worst-region name matches. Linprobe: ID 48.14, OOD 43.25, worst region Africa 29.85; FT (ft_zs) OOD mean 59.52. DINOv2 numbers recomputed from preds match kaggle_runs/final/analysis/wise.csv to 0.00e+00 points.

| backbone | method | ID test | OOD test | worst region | worst year | ID−OOD gap | α (ID val) |
|---|---|---|---|---|---|---|---|
| DINOv2 | LP (1 run) | 45.2 | 40.0 | 24.9 (Africa) | 37.2 | 5.2 |  |
| DINOv2 | FT | 70.3 ± 0.5 | 64.4 ± 0.3 | 44.5 ± 0.8 (Africa) | 59.5 ± 0.3 | 5.9 ± 0.4 |  |
| DINOv2 | LP-FT | 69.0 ± 0.3 | 61.6 ± 0.3 | 41.3 ± 0.8 (Africa) | 56.9 ± 0.3 | 7.4 ± 0.1 |  |
| DINOv2 | WiSE-LP | 69.0 ± 0.3 | 61.6 ± 0.3 | 41.3 ± 0.8 (Africa) | 56.9 ± 0.3 | 7.4 ± 0.1 | 1/1/1 |
| CLIP | Zero-shot (1 run) | 21.1 | 23.4 | 18.1 (Asia) | 22.0 | -2.4 |  |
| CLIP | LP (1 run) | 48.1 | 43.2 | 29.8 (Africa) | 40.4 | 4.9 |  |
| CLIP | FT | 67.5 ± 0.2 | 59.5 ± 0.2 | 37.5 ± 1.2 (Africa) | 54.8 ± 0.2 | 8.0 ± 0.1 |  |
| CLIP | FT random head (1 run) | 65.7 | 57.4 | 36.1 (Africa) | 51.9 | 8.3 |  |
| CLIP | LP-FT | 66.7 ± 0.2 | 58.1 ± 0.3 | 36.6 ± 1.1 (Africa) | 53.5 ± 0.6 | 8.6 ± 0.2 |  |
| CLIP | WiSE-LP | 66.7 ± 0.1 | 59.3 ± 0.2 | 37.9 ± 0.8 (Africa) | 54.9 ± 0.4 | 7.3 ± 0.3 | 0.8/0.8/0.8 |
| CLIP | WiSE-ZS | 67.5 ± 0.2 | 59.8 ± 0.7 | 37.6 ± 1.3 (Africa) | 55.2 ± 0.7 | 7.7 ± 0.5 | 1/1/0.8 |

**Africa single-unit residential (OOD test).** % of SUR images predicted place_of_worship, Africa vs elsewhere: DINOv2 LP 52.8 vs 30.6; DINOv2 FT 37.7 vs 13.8; DINOv2 LP-FT 36.7 vs 18.1; CLIP LP 53.7 vs 32.9; CLIP FT 43.3 vs 16.9; CLIP FT random head 54.9 vs 27.9; CLIP LP-FT 45.0 vs 15.6. Train prior: 36.3% of African train images are place_of_worship (vs 5.1% elsewhere). Both frozen backbones' LPs send about half of African houses to place_of_worship, which supports the label-prior explanation over a CLIP-specific one.

**Findings and surprises**

- DINOv2 FT beats CLIP FT on OOD test by +4.9 points (64.4 vs 59.5) and on ID by +2.8. DINOv2 FT starts from a random head; the like-for-like CLIP run (ft_rand, 1 seed) is 65.7/57.4, so the head-matched OOD gap is +7.0.
- DINOv2: LP-FT − FT on OOD = -2.8 (ID -1.3).
- CLIP: LP-FT − FT on OOD = -1.4 (ID -0.8).
- DINOv2 WiSE-LP (α 1/1/1): OOD 61.6 vs LP-FT 61.6 (+0.0) and FT 64.4 (-2.8); OOD-val α 0.8/1/1 gives OOD 61.5.
- CLIP WiSE-LP (α 0.8/0.8/0.8): OOD 59.3 vs LP-FT 58.1 (+1.3) and FT 59.5 (-0.2); OOD-val α 0.8/0.8/0.8 gives OOD 59.3.
- DINOv2 WiSE on the full 11-point grid would pick α 0.9/1/0.9 (ID 69.1, OOD 61.7); the CLIP-grid restriction picks 1/1/1.
- CLIP WiSE-ZS per-seed ID-val α = 1/1/0.8 (OOD 59.81). The teammate's method_table row 'wise_zs(a=1.0,IDval)' (α chosen on the seed-mean ID val) has OOD 59.52, so this row differs from his by the selection rule only. WiSE-LP: ours 59.35 vs his 'wise_lp(a=0.8,IDval)' 59.35.
- Africa is the worst OOD region for every adapted model on both backbones. FT drop ID→OOD in Africa: DINOv2 36.2, CLIP 38.1 points; next-largest drop: DINOv2 Oceania 10.8, CLIP Oceania 13.5.
- 2017 FT accuracy, Africa vs other regions: DINOv2 41.0 vs 65.3; CLIP 36.6 vs 60.4.

**Figure captions**

- fig_wise_both: ID test vs OOD test, seed means. DINOv2 curve shows all 11 α (θ0 = LP, θ1 = LP-FT); CLIP curves use the 7-point grid. Diamonds are FT (hollow = CLIP from a random head, 1 seed). Grey line is ID = OOD.
- fig_region_both: FT, seed mean. Dark bar = OOD test, light bar behind = ID test. Regions in fixed order, sorted by DINOv2 FT drop, largest first: Africa, Oceania, Americas, Asia, Europe. 'Other' dropped.
- fig_year_africa: FT, seed mean, all four eval splits pooled by year (ID years 2002–2012 = id_val + id_test; 2013–15 = OOD val; 2016–17 = OOD test, shaded). Year × group cells with < 50 images are not plotted: Africa 2002 (n=28), Africa 2003 (n=2), Africa 2004 (n=5), Africa 2005 (n=3), Africa 2006 (n=19), Africa 2007 (n=12), Africa 2008 (n=4), Africa 2009 (n=3). See year_africa.csv (plotted, note columns).
