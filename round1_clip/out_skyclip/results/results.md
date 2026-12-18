# SkyCLIP ViT-B/32 on FMoW-WILDS: results

All numbers are accuracy (%) from per-example predictions.

## Main table (mean over seeds where available)

| Method | seeds | ID test | OOD test | OOD worst-region | OOD worst-year |
|---|---|---|---|---|---|
| ft_rand | 3 | 59.8 ± 0.2 | 50.9 ± 0.7 | 29.1 ± 0.4 | 44.8 |
| ft_rand_lr1e-04 | 1 | 49.4 | 41.8 | 23.3 | 36.1 |
| ft_rand_lr1e-05 | 1 | 58.0 | 49.2 | 28.6 | 42.7 |
| ft_zs | 3 | 62.7 ± 0.3 | 54.3 ± 0.2 | 32.2 ± 0.5 | 49.2 |
| ft_zs_lr1e-04 | 1 | 58.8 | 49.8 | 29.1 | 44.5 |
| ft_zs_lr1e-05 | 1 | 62.6 | 54.8 | 33.0 | 49.7 |
| linprobe | 1 | 48.9 | 44.2 | 27.3 | 39.7 |
| lpft | 3 | 61.5 ± 0.3 | 52.1 ± 0.6 | 31.2 ± 1.1 | 47.0 |
| lpft_lr1e-04 | 1 | 58.5 | 49.5 | 28.8 | 44.5 |
| lpft_lr1e-05 | 1 | 61.1 | 52.4 | 31.7 | 47.2 |
| lpft_lr3e-06 | 1 | 58.0 | 48.7 | 28.4 | 43.6 |
| wise_lp(a=0.8,IDval) | 3 | 62.4 ± 0.3 | 54.2 ± 0.5 | 32.5 ± 0.8 | 49.2 |
| wise_zs(a=0.8,IDval) | 3 | 62.9 ± 0.1 | 56.2 ± 0.2 | 33.7 ± 1.3 | 51.0 |
| zeroshot | 1 | 20.7 | 21.5 | 12.1 | 17.1 |

## WiSE-FT: alpha chosen on validation

| start | alpha picked on | alpha | ID test | OOD test | worst-region |
|---|---|---|---|---|---|
| lp | id_val | 0.80 | 62.4 | 54.2 | 32.5 |
| lp | ood_val | 0.80 | 62.4 | 54.2 | 32.5 |
| zs | id_val | 0.80 | 62.9 | 56.2 | 33.7 |
| zs | ood_val | 0.80 | 62.9 | 56.2 | 33.7 |

## Bootstrap 95% CIs (OOD test)

| run | OOD acc | CI | worst-region | CI |
|---|---|---|---|---|
| ft_rand_lr1e-04_s0 | 41.8 | [41.2, 42.4] | 23.3 | [21.6, 24.8] |
| ft_rand_lr1e-05_s0 | 49.2 | [48.6, 49.9] | 28.6 | [26.9, 30.4] |
| ft_rand_s0 | 50.4 | [49.7, 51.0] | 29.0 | [27.3, 30.8] |
| ft_zs_lr1e-04_s0 | 49.8 | [49.1, 50.4] | 29.1 | [27.3, 30.9] |
| ft_zs_lr1e-05_s0 | 54.8 | [54.1, 55.4] | 33.0 | [31.2, 34.9] |
| ft_zs_s0 | 54.3 | [53.6, 54.9] | 31.7 | [29.8, 33.5] |
| linprobe | 44.2 | [43.6, 44.8] | 27.3 | [25.6, 29.0] |
| lpft_lr1e-04_s0 | 49.5 | [48.8, 50.1] | 28.8 | [27.2, 30.5] |
| lpft_lr1e-05_s0 | 52.4 | [51.7, 53.0] | 31.7 | [30.0, 33.4] |
| lpft_lr3e-06_s0 | 48.7 | [48.0, 49.3] | 28.4 | [26.6, 30.1] |
| lpft_s0 | 52.7 | [52.0, 53.4] | 32.5 | [30.7, 34.3] |
| zeroshot | 21.5 | [20.9, 22.0] | 12.1 | [10.8, 13.4] |
| wise_lp_s0_a0.80 | 54.7 | [54.1, 55.3] | 33.4 | [31.6, 35.2] |
| wise_zs_s0_a0.80 | 56.0 | [55.3, 56.6] | 32.4 | [30.5, 34.2] |

Figures: wise_curve.png, by_year_region.png, id_by_year.png. Tables: by_region.csv, by_year.csv, class_drop_worst_region.csv, top_confusions_worst_region.csv.
