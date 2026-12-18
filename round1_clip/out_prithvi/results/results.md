# Prithvi-EO-2.0-100M-TL on FMoW-WILDS: results

All numbers are accuracy (%) from per-example predictions.

## Main table (mean over seeds where available)

| Method | seeds | ID test | OOD test | OOD worst-region | OOD worst-year |
|---|---|---|---|---|---|
| ft_rand | 1 | 38.6 | 32.6 | 20.5 | 27.7 |
| ft_rand_lr1e-04 | 3 | 38.7 ± 0.5 | 32.9 ± 0.3 | 21.4 ± 0.6 | 28.2 |
| ft_rand_lr1e-04_ls100 | 3 | 54.4 ± 0.1 | 44.7 ± 0.4 | 25.7 ± 0.8 | 39.6 |
| ft_rand_lr1e-05 | 1 | 31.5 | 26.4 | 18.1 | 22.3 |
| ft_rand_lr3e-04 | 1 | 37.4 | 30.8 | 20.2 | 25.6 |
| linprobe | 1 | 31.8 | 24.9 | 17.3 | 23.1 |
| lpft | 1 | 51.6 | 42.0 | 25.2 | 37.2 |
| lpft_lr1e-04 | 3 | 54.7 ± 0.3 | 45.2 ± 0.3 | 26.0 ± 0.2 | 40.2 |
| lpft_lr1e-05 | 1 | 45.7 | 37.0 | 21.9 | 33.2 |
| lpft_lr3e-04 | 1 | 52.7 | 43.4 | 25.2 | 38.2 |
| lpft_lr3e-06 | 1 | 38.7 | 30.8 | 19.3 | 27.6 |
| wise_lp(a=1.0,IDval) | 3 | 54.7 ± 0.3 | 45.2 ± 0.3 | 26.0 ± 0.2 | 40.2 |

## WiSE-FT: alpha chosen on validation

| start | alpha picked on | alpha | ID test | OOD test | worst-region |
|---|---|---|---|---|---|
| lp | id_val | 1.00 | 54.7 | 45.2 | 26.0 |
| lp | ood_val | 0.80 | 53.9 | 46.2 | 26.4 |

## Bootstrap 95% CIs (OOD test)

| run | OOD acc | CI | worst-region | CI |
|---|---|---|---|---|
| ft_rand_lr1e-04_ls100_s0 | 45.1 | [44.4, 45.8] | 25.9 | [24.2, 27.7] |
| ft_rand_lr1e-04_s0 | 33.1 | [32.5, 33.7] | 22.1 | [20.5, 23.8] |
| ft_rand_lr1e-05_s0 | 26.4 | [25.8, 27.0] | 18.1 | [16.6, 19.5] |
| ft_rand_lr3e-04_s0 | 30.8 | [30.1, 31.4] | 20.2 | [18.7, 21.8] |
| ft_rand_s0 | 32.6 | [32.0, 33.2] | 20.5 | [19.0, 22.1] |
| linprobe | 24.9 | [24.3, 25.4] | 17.3 | [15.8, 18.7] |
| lpft_lr1e-04_s0 | 45.6 | [44.9, 46.2] | 26.3 | [24.6, 27.9] |
| lpft_lr1e-05_s0 | 37.0 | [36.4, 37.6] | 21.9 | [20.3, 23.6] |
| lpft_lr3e-04_s0 | 43.4 | [42.7, 44.0] | 25.2 | [23.5, 26.7] |
| lpft_lr3e-06_s0 | 30.8 | [30.2, 31.4] | 19.3 | [17.7, 20.8] |
| lpft_s0 | 42.0 | [41.4, 42.6] | 25.2 | [23.6, 26.9] |

Figures: wise_curve.png, by_year_region.png, id_by_year.png. Tables: by_region.csv, by_year.csv, class_drop_worst_region.csv, top_confusions_worst_region.csv.
