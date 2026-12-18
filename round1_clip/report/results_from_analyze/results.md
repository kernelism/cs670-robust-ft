# CLIP ViT-B/16 on FMoW-WILDS: results

All numbers are accuracy (%) from per-example predictions.

## Main table (mean over seeds where available)

| Method | seeds | ID test | OOD test | OOD worst-region | OOD worst-year |
|---|---|---|---|---|---|
| ft_rand | 1 | 65.7 | 57.4 | 36.1 | 51.9 |
| ft_zs | 3 | 67.5 ± 0.2 | 59.5 ± 0.2 | 37.5 ± 1.2 | 54.8 |
| linprobe | 1 | 48.1 | 43.2 | 29.8 | 40.4 |
| lpft | 3 | 66.7 ± 0.2 | 58.1 ± 0.3 | 36.6 ± 1.1 | 53.5 |
| wise_lp(a=0.8,IDval) | 3 | 66.7 ± 0.1 | 59.3 ± 0.2 | 37.9 ± 0.8 | 54.9 |
| wise_zs(a=1.0,IDval) | 3 | 67.5 ± 0.2 | 59.5 ± 0.2 | 37.5 ± 1.2 | 54.8 |
| zeroshot | 1 | 21.1 | 23.4 | 18.1 | 22.0 |

## WiSE-FT: alpha chosen on validation

| start | alpha picked on | alpha | ID test | OOD test | worst-region |
|---|---|---|---|---|---|
| lp | id_val | 0.80 | 66.7 | 59.3 | 37.9 |
| lp | ood_val | 0.80 | 66.7 | 59.3 | 37.9 |
| zs | id_val | 1.00 | 67.5 | 59.5 | 37.5 |
| zs | ood_val | 0.80 | 67.4 | 60.7 | 38.2 |

## Bootstrap 95% CIs (OOD test)

| run | OOD acc | CI | worst-region | CI |
|---|---|---|---|---|
| ft_rand_s0 | 57.4 | [56.8, 58.1] | 36.1 | [34.3, 38.1] |
| ft_zs_s0 | 59.3 | [58.7, 59.9] | 38.5 | [36.7, 40.4] |
| linprobe | 43.2 | [42.6, 43.8] | 29.8 | [28.2, 31.5] |
| lpft_s0 | 57.8 | [57.1, 58.3] | 36.3 | [34.6, 38.2] |
| zeroshot | 23.4 | [22.8, 24.0] | 18.1 | [17.1, 19.2] |
| wise_lp_s0_a0.80 | 59.1 | [58.4, 59.7] | 37.1 | [35.2, 39.0] |
| wise_zs_s0_a1.00 | 59.3 | [58.7, 59.9] | 38.5 | [36.7, 40.4] |

Figures: wise_curve.png, by_year_region.png, id_by_year.png. Tables: by_region.csv, by_year.csv, class_drop_worst_region.csv, top_confusions_worst_region.csv.
