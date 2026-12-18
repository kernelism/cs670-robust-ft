# Reproducibility: CLIP ViT-B/16 on FMoW-WILDS

## Hardware and software
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB (compute capability 12.0), driver 591.97. Windows 11.
- Python 3.11.9. torch 2.11.0+cu128 (CUDA 12.8; Blackwell GPUs need the cu128 build). torchvision 0.26.0. open_clip_torch 4.2.2. wilds 2.0.1. numpy 2.4.6. pandas 3.1.2. matplotlib 3.11.2.
- Mixed precision: bf16 autocast. Weights and optimizer state are in fp32.
- Peak VRAM in training: 2.99 GiB at batch 16.

## Data
- FMoW-WILDS v1.1, official split (`split_scheme=official`). The download comes from the WILDS HuggingFace mirror (53.9 GB, 523,847 images), and downloading plus extraction took 61 min.
- Split sizes: train 76,863. ID val 11,483. ID test 11,327. OOD val 19,915 (2013–2015). OOD test 22,108 (2016–2017).
- Eval caches: uint8 224×224 memmaps, 9.8 GB total. They are bicubic-resized and center-cropped, which is the CLIP eval transform.

## Exact commands
From `C:\CS 670 Final Project`:
```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install wilds open_clip_torch pandas matplotlib
# download (once)
.venv\Scripts\python -c "from wilds import get_dataset; get_dataset(dataset='fmow', root_dir='data', download=True)"
cd clip_fmow
..\.venv\Scripts\python clip_fmow.py prep --data ../data --out ../out --workers 4
cd ..
bash clip_fmow/run_full.sh          # base, ft x6, wise x6, analyze, crosscheck, ft random, analyze
.venv\Scripts\python report\make_report_assets.py --out out --data data --report report
```
`run_full.sh` lists every command with its flags. The timestamped run log is in `logs/timeline.txt`, and each stage writes its own log to `logs/<stage>.log`.

A dry run came first: base on a 20k subset, FT for 1 epoch, WiSE, analyze and crosscheck. Its logs are in `logs/dry_*.log`. Its outputs were deleted before the full run, and only the eval caches were kept.

## Hyperparameters
| Item | Value | How chosen |
|---|---|---|
| Backbone | OpenAI CLIP ViT-B/16 (`ViT-B-16-quickgelu`, `pretrained=openai`) | proposal |
| Zero-shot head | 62 WILDS class names (`_` → space) × 5 templates ("a satellite photo of {}." etc.), averaged and normalised text embeddings, × logit scale 100 | fixed a priori |
| Linear probe | L-BFGS multinomial logistic regression (300 iters) on L2-normalised frozen features of the full train split. wd grid {0, 1e-7, 1e-6, 1e-5, 1e-4}, **1e-7 chosen** | ID val |
| FT / LP-FT | AdamW, lr 3e-5, wd 0.1, 300 warm-up steps then cosine, batch 16 × grad-accum 8 = 128, 5 epochs (3,000 steps), grad-clip 1.0, last epoch kept | fixed a priori (not swept) |
| Train augmentation | RandomResizedCrop(224, scale 0.5–1, bicubic) and horizontal flip | fixed a priori |
| FT head init | FT: zero-shot head. LP-FT: LP head. Optional variant: random (default `nn.Linear` init) | proposal |
| WiSE-FT | θ = (1−α)θ_start + αθ_FT for encoder **and** head, α ∈ {0, .2, .4, .5, .6, .8, 1} | α on ID val (primary) and OOD val (secondary) |
| Seeds | 0, 1, 2 for FT, LP-FT and WiSE-FT. Zero-shot and LP are deterministic. ft_random uses seed 0 only | proposal |
| Bootstrap | 1,000 resamples stratified by region, seed-0 predictions, percentile 95% CI | fixed a priori |

The seed controls head init (random variant only), data order and augmentation. The LP subset sampler is fixed at seed 0, but with the full train split no subset is used.

## Runtime
| Stage | Wall-clock |
|---|---|
| Download + extract | 61 min |
| prep (eval caches) | 5.5 min |
| Dry run (all stages, 20k subset) | about 25 min |
| base (zero-shot + full-data LP) | 9.2 min |
| FT, one run (5 epochs + evals) | 38.7–41.7 min. One epoch takes 423–454 s at about 175 img/s |
| WiSE sweep, one run (5 interior α × 4 eval splits) | 10.9–12.5 min |
| Full main pipeline (base → 6 FT → 6 WiSE → analyze → crosscheck) | **5 h 17 min** (19:57 → 01:14) |
| Optional ft_random (seed 0) | 41.7 min |
| **Total GPU wall-clock incl. dry run and ft_random** | **about 6 h 30 min** (plus 61 min download) |

## Verification performed
- Zero-shot accuracy is 21.1% ID and 23.4% OOD, within the expected 20–30%. The published CLIP ViT-B/16 figure is 20.4% ID (FLYP, Table 1).
- WiSE endpoints: with real interpolation at α=0 and α=1 (`--verify_endpoints`, seed 0, both starts), predictions agree 100.0000% with the zero-shot/LP and FT/LP-FT predictions on ID val.
- Our accuracy, worst-region and worst-year metrics match WILDS `dataset.eval()` on 6 runs × 4 splits, with max |diff| 2.9e-8 (`out/results/crosscheck_wilds_eval.csv`). The labels, regions and years in the cache match WILDS order exactly; this is asserted.
- No NaN or inf losses occurred. The loss check raises an error on non-finite values.
- Seed std of OOD-average accuracy is 0.1–0.3 points.
