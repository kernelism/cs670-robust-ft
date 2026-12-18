WILDS FMoW leaderboard (https://wilds.stanford.edu/leaderboard/, accessed 2026-12-15) with our runs. OOD test accuracy in %, mean (std) over seeds (single runs have no std). Ranked by worst-region accuracy (Other excluded). \* = extra pretraining data (foundation models). Our numbers use the official WILDS evaluator (rft.wilds_eval); 'old recipe' marks the first-round ViT-B runs.

| rank | entry | model | OOD worst region | OOD avg | seeds | source |
|---|---|---|---|---|---|---|
| 1 | Latent Domain Modeling (w/ GeoCLIP)* | CLIP ViT-L/14@336px + GeoCLIP location encoder | 55.7 (1.15) | 66.6 (0.71) | 3 | WILDS leaderboard |
| 2 | AutoFT* | CLIP ViT-L/14@336px | 51.8 (0.41) | 68.2 (0.05) | 3 | WILDS leaderboard |
| 3 | SGD (Freeze-Embed)* | CLIP ViT-L/14@336px | 50.3 (1.1) | 68.3 (0.42) | 3 | WILDS leaderboard |
| 4 | Model Soups* | CLIP ViT-L | 47.6 (0.33) | 69.5 (0.08) | 3 | WILDS leaderboard |
| 5 | ERM* | CLIP ViT-L | 46.1 (0.59) | 66.9 (0.17) | 3 | WILDS leaderboard |
| 6 | WiSE-FT (zero-shot start), α=0.8 (ours)* | CLIP ViT-L/14 | 42.7 | 64.4 | 1 | ours, matched recipe |
| 7 | FT (zero-shot head) (ours)* | CLIP ViT-L/14 | 42.4 | 63.2 | 1 | ours, matched recipe |
| 8 | FT (ours)* | DINOv3 ViT-L/16 (web) | 42.4 | 63.5 | 1 | ours, matched recipe |
| 9 | FT (region-class reweighted) (ours)* | DINOv3 ViT-L/16 (sat493m) | 40.8 | 52.1 | 1 | ours, matched recipe |
| 10 | LP-FT (ours)* | DINOv3 ViT-L/16 (web) | 40.1 | 61.5 | 1 | ours, matched recipe |
| 11 | WiSE-FT (LP start), α=1 (ours)* | DINOv3 ViT-L/16 (web) | 40.1 | 61.5 | 1 | ours, matched recipe |
| 12 | LP-FT (ours)* | DINOv3 ViT-L/16 (sat493m) | 37.3 | 57.2 | 1 | ours, matched recipe |
| 13 | WiSE-FT (LP start), α=1 (ours)* | DINOv3 ViT-L/16 (sat493m) | 37.3 | 57.2 | 1 | ours, matched recipe |
| 14 | FT (ours)* | DINOv3 ViT-L/16 (sat493m) | 36.8 | 57.6 | 1 | ours, matched recipe |
| 15 | LP (ours)* | CLIP ViT-L/14 | 33.8 | 50.6 | 1 | ours, matched recipe |
| 16 | LP (ours)* | RemoteCLIP ViT-L/14 | 33.3 | 47.6 | 1 | ours, matched recipe |
| 17 | LP (ours)* | SkyCLIP ViT-L/14 | 33.3 | 51.9 | 1 | ours, matched recipe |
| 18 | FT (ours)* | Satlas Swin-v2-B (NAIP) | 32.0 | 51.8 | 1 | ours, matched recipe |
| 19 | ERM (grid search) | DenseNet121 | 31.3 (0.17) | 52.7 (0.23) | 3 | WILDS leaderboard |
| 20 | LP (ours)* | DINOv3 ViT-L/16 (web) | 30.4 | 46.2 | 1 | ours, matched recipe |
| 21 | LP-FT (ours)* | Satlas Swin-v2-B (NAIP) | 29.9 | 49.2 | 1 | ours, matched recipe |
| 22 | WiSE-FT (LP start), α=1 (ours)* | Satlas Swin-v2-B (NAIP) | 29.9 | 49.2 | 1 | ours, matched recipe |
| 23 | LP (ours)* | DINOv3 ViT-L/16 (sat493m) | 28.8 | 41.4 | 1 | ours, matched recipe |
| 24 | LP @512 (ours)* | Satlas Swin-v2-B (NAIP) | 24.7 | 40.9 | 1 | ours, matched recipe |
| 25 | Zero-shot (ours)* | CLIP ViT-L/14 | 23.9 | 28.4 | 1 | ours, matched recipe |
| 26 | LP (ours)* | Satlas Swin-v2-B (NAIP) | 22.0 | 35.4 | 1 | ours, matched recipe |
| 27 | Zero-shot (ours)* | SkyCLIP ViT-L/14 | 18.8 | 29.9 | 1 | ours, matched recipe |
| 28 | Zero-shot (ours)* | RemoteCLIP ViT-L/14 | 15.5 | 19.3 | 1 | ours, matched recipe |
