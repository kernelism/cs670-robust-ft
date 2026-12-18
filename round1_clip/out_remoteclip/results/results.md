# RemoteCLIP ViT-B/32 on FMoW-WILDS: results

All numbers are accuracy (%) from per-example predictions.

## Main table (mean over seeds where available)

| Method | seeds | ID test | OOD test | OOD worst-region | OOD worst-year |
|---|---|---|---|---|---|
| ft_rand | 3 | 60.0 ± 0.3 | 51.3 ± 0.2 | 31.5 ± 0.9 | 45.8 |
| ft_rand_lr1e-04 | 1 | 51.0 | 43.2 | 24.3 | 37.3 |
| ft_rand_lr1e-05 | 1 | 56.7 | 48.9 | 30.1 | 43.7 |
| ft_zs | 3 | 62.0 ± 0.3 | 53.3 ± 0.2 | 32.2 ± 0.4 | 48.7 |
| ft_zs_lr1e-04 | 1 | 58.8 | 49.6 | 30.0 | 45.1 |
| ft_zs_lr1e-05 | 1 | 60.9 | 52.5 | 33.2 | 48.0 |
| linprobe | 1 | 44.4 | 39.4 | 24.6 | 36.3 |
| lpft | 3 | 60.6 ± 0.1 | 52.0 ± 0.2 | 30.2 ± 0.2 | 46.9 |
| lpft_lr1e-04 | 1 | 58.5 | 49.3 | 29.7 | 45.1 |
| lpft_lr1e-05 | 1 | 59.6 | 50.4 | 29.1 | 45.9 |
| lpft_lr3e-06 | 1 | 56.1 | 47.1 | 27.8 | 42.5 |
| wise_lp(a=0.8,IDval) | 3 | 60.7 ± 0.2 | 52.6 ± 0.1 | 31.2 ± 0.2 | 47.4 |
| wise_zs(a=1.0,IDval) | 3 | 62.0 ± 0.3 | 53.3 ± 0.2 | 32.2 ± 0.4 | 48.7 |
| zeroshot | 1 | 11.2 | 11.6 | 9.5 | 11.6 |

## WiSE-FT: alpha chosen on validation

| start | alpha picked on | alpha | ID test | OOD test | worst-region |
|---|---|---|---|---|---|
| lp | id_val | 0.80 | 60.7 | 52.6 | 31.2 |
| lp | ood_val | 0.80 | 60.7 | 52.6 | 31.2 |
| zs | id_val | 1.00 | 62.0 | 53.3 | 32.2 |
| zs | ood_val | 1.00 | 62.0 | 53.3 | 32.2 |

## Bootstrap 95% CIs (OOD test)

| run | OOD acc | CI | worst-region | CI |
|---|---|---|---|---|
| ft_rand_lr1e-04_s0 | 43.2 | [42.5, 43.8] | 24.3 | [22.8, 26.0] |
| ft_rand_lr1e-05_s0 | 48.9 | [48.2, 49.5] | 30.1 | [28.3, 31.9] |
| ft_rand_s0 | 51.1 | [50.4, 51.8] | 31.2 | [29.3, 32.9] |
| ft_zs_lr1e-04_s0 | 49.6 | [48.9, 50.2] | 30.0 | [28.3, 31.8] |
| ft_zs_lr1e-05_s0 | 52.5 | [51.8, 53.1] | 33.2 | [31.5, 35.1] |
| ft_zs_s0 | 53.4 | [52.8, 54.1] | 31.8 | [30.0, 33.7] |
| linprobe | 39.4 | [38.8, 40.1] | 24.6 | [23.1, 26.2] |
| lpft_lr1e-04_s0 | 49.3 | [48.6, 49.9] | 29.7 | [27.9, 31.4] |
| lpft_lr1e-05_s0 | 50.4 | [49.7, 51.0] | 29.1 | [27.5, 30.9] |
| lpft_lr3e-06_s0 | 47.1 | [46.4, 47.8] | 27.8 | [26.1, 29.4] |
| lpft_s0 | 51.8 | [51.1, 52.4] | 30.4 | [28.6, 32.1] |
| zeroshot | 11.6 | [11.2, 12.1] | 9.5 | [8.8, 10.2] |
| wise_lp_s0_a0.80 | 52.5 | [51.9, 53.1] | 31.4 | [29.6, 33.1] |
| wise_zs_s0_a1.00 | 53.4 | [52.8, 54.1] | 31.8 | [30.0, 33.7] |

Figures: wise_curve.png, by_year_region.png, id_by_year.png. Tables: by_region.csv, by_year.csv, class_drop_worst_region.csv, top_confusions_worst_region.csv.
