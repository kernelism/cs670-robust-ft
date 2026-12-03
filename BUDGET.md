# Compute budget (2026-12-02)

Measured on the Mac (M5, 16 GB, MPS, fp32, no AMP) with `scripts/benchmark.py` on synthetic
224x224 images; T4 numbers are estimates until the Colab `benchmark` stage is run once
(it prints exact T4 img/s and CUDA peak memory and writes `outputs/benchmark_cuda.json`).

## Throughput

| backbone | MPS inference (b=64) | MPS train (micro 32) | MPS train, grad ckpt | T4 inference (est.) | T4 train, AMP (est.) |
|---|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14 @224 (257 tokens) | 62.8 img/s | 15.8 img/s | 12.6 img/s | ~210 img/s | ~53 img/s |
| CLIP ViT-B/16 @224 (197 tokens) | 86.4 img/s | 23.0 img/s | 18.8 img/s | ~289 img/s | ~77 img/s |

How the T4 column was estimated:
- Anchor: ViT-B/16 on a T4, FP16, batch 32, about 289 img/s inference (87.9 img/s in FP32), from
  [arXiv:2610.33965](https://arxiv.org/pdf/2610.33965), Table 9 (Tesla T4 in a Kaggle notebook,
  PyTorch 2.10, CUDA 12.8). I found no published T4 *training* number for ViT-B.
- DINOv2/CLIP ratio from the MPS runs (0.73 inference, 0.69 train), which matches the token-count
  ratio (197/257 = 0.77 plus the quadratic attention term).
- Train/inference ratio from the MPS runs (0.27 CLIP, 0.25 DINOv2: forward + backward + AdamW
  step is about 3.7-4x a forward).
- Training full fine-tuning on MPS is too slow to be useful (one 40k-image epoch = 42 min for
  DINOv2), so the Mac does data prep, feature extraction, the linear probes, tests and analysis.
- Colab's free tier has 2 vCPUs. JPEG decode of a 224px image is ~1-2 ms, so 2 DataLoader
  workers keep up with training (~50-80 img/s) but may cap inference near ~300-500 img/s.

## Peak memory, full fine-tuning (does LoRA need to exist?)

MPS measurement (fp32, `torch.mps.driver_allocated_memory()` after a step, includes the allocator's
cache, so an upper bound):

| backbone | micro 16 | micro 32 | micro 16 + ckpt | micro 32 + ckpt |
|---|---:|---:|---:|---:|
| DINOv2 ViT-B/14 | 5.77 GB | 8.64 GB | 2.08 GB | 3.71 GB |
| CLIP ViT-B/16 | 3.72 GB | 6.39 GB | 1.85 GB | 2.56 GB |

T4 with AMP fp16 (estimate): fixed cost = fp32 weights + grads + AdamW moments = 86.6M x 16 B
= 1.4 GB, plus ~0.4 GB CUDA context/workspace. Activations: the MPS slope is 179 MB/img (DINOv2)
and 167 MB/img (CLIP) in fp32; AMP stores most of them in fp16, so roughly half. That agrees with
the Korthikanti et al. (2022) count of about s*h*34 bytes per layer per image with fused SDPA
attention (timm uses `F.scaled_dot_product_attention`): 257*768*34*12 = 81 MB/img for DINOv2.

| backbone | micro 32, AMP | micro 64, AMP | micro 32, AMP + ckpt | micro 64, AMP + ckpt |
|---|---:|---:|---:|---:|
| DINOv2 ViT-B/14 | ~4.7 GB | ~7.5 GB | ~2.5 GB | ~3.1 GB |
| CLIP ViT-B/16 | ~4.5 GB | ~7.1 GB | ~2.4 GB | ~2.9 GB |

Even the pessimistic fp32 extrapolation for DINOv2 at micro 64 (2.9 + 64 x 0.179 = 14.4 GB) is
under 16 GB. **Full fine-tuning fits a 16 GB T4 at micro-batch 32 (the config default) and
probably 64 without gradient checkpointing, so LoRA and quantisation are not needed.** `--lora_rank`
exists as an untested-at-scale fallback only. Gradient checkpointing costs ~20-25% speed (MPS:
15.8 -> 12.6 img/s), so use it only if the benchmark stage shows an OOM. The effective batch stays
128 whatever micro-batch is used (gradient accumulation; tested).

## GPU-hours for the plan, per backbone (T4 estimates)

One run = E epochs of training + an id_val eval after every epoch + a final eval of best.pt on
the 4 eval splits (64,833 images). Plan = 3-lr FT grid + 3-lr LP-FT grid (seed 0), then seeds 1-2
for the selected FT and LP-FT lr (4 runs), then WiSE (11 alphas x 4 eval splits) for each of the
3 LP-FT seeds. Features + LP run on the Mac (DINOv2 0.63 h, CLIP 0.46 h for all 141,696 images;
on a T4 0.19 h / 0.14 h).

| train set | epochs | DINOv2 per run | DINOv2 total | CLIP per run | CLIP total |
|---|---:|---:|---:|---:|---:|
| full (76,863) | 10 | 4.27 h | 45.5 h | 2.95 h | 31.5 h |
| full (76,863) | 5 | 2.18 h | 24.6 h | 1.50 h | 17.1 h |
| 40k subset | 10 | 2.33 h | 26.2 h | 1.62 h | 18.2 h |
| **40k subset** | **5** | **1.21 h** | **14.9 h** | **0.84 h** | **10.4 h** |
| 20k subset | 10 | 1.29 h | 15.7 h | 0.89 h | 11.0 h |
| 20k subset | 5 | 0.69 h | 9.7 h | 0.48 h | 6.8 h |

Totals split as (DINOv2, 40k, 5 ep): grid 7.3 h + extra seeds 4.8 h + WiSE 2.8 h (0.94 h per sweep).
CLIP adds Parthav's zero-shot-start WiSE sweeps (0.69 h each) on top of the CLIP column.

## Recommendation

- **40k stratified subset, 5 epochs, for both backbones: ~25 GPU-h together.** Same number of
  examples seen as 20k x 10 epochs but twice the distinct images. That fits one Kaggle week
  (30 h, and T4 x2 runs two jobs at once, so ~13 h wall-clock) or a few Colab sessions per person.
  Eval splits stay full; the LP is also run on the full train set as the cheap full-data reference
  (PLAN.md fallback).
- Full data at 5 epochs is 24.6 h for DINOv2 alone; only worth it if Kaggle hours are left after
  the subset plan.
- WiSE-FT used 10 epochs; we use 5 for budget, the same for FT and LP-FT. Say so in the report.
- Sessions die: every stage resumes (finetune from `last.pt` per epoch, features per split, WiSE
  per alpha). Use `MAX_HOURS` so a run stops cleanly before Colab/Kaggle cuts it off.
