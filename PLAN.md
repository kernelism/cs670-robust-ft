# CS670 project — DINOv2 side (Arjhun)

Proposal: `../proposal/main.tex`. Today 2026-12-02. Poster Dec 7–13, report by Dec 18.
Midterm 2 is Dec 8, so runs must be cheap to launch and fully scripted.

## My parts (Table 1)
- Own: DINOv2 ViT-B/14 pipeline — FMoW-WILDS loader, linear probe (LP), standard
  fine-tuning (FT), LP-FT, sanity check of numbers.
- Shared with Parthav (CLIP): WiSE-FT sweeps + starting-point comparison; region/year
  breakdown and failure analysis; poster; report.

## Compute
Kaggle (30 GPU-h/week, T4x2/P100) or Colab. Mac M5 (MPS, 16 GB) for data prep,
feature extraction, linear probes, tests, smoke runs. Code must run unchanged on all
three (device auto-detect, AMP on CUDA only).

## Data contract (shared by every module)
FMoW-WILDS v1.1, official WILDS splits only. Raw download lives in `~/data/fmow/raw`
(never in the repo). Compact copy for upload to Kaggle/Drive: `~/data/fmow/compact/`

- `metadata.parquet`, one row per image in the 5 official splits:
  `idx` (int, WILDS index = row in rgb_metadata.csv), `split` in
  {train, id_val, id_test, val, test} (WILDS names; val/test = OOD), `y` (int 0..61),
  `category` (str), `region` (int, WILDS region id), `region_name` (str), `year` (int).
- `images/<split>.zip`: ZIP_STORED, members `<idx>.jpg`, RGB 224x224, JPEG quality 95.
  Re-encoding is documented in the report; applied identically to every method.
- `classes.json`: list of 62 category names in label order.
- `README.md`: source URL, counts per split, conversion settings.

Expected split sizes (WILDS paper): train 76,863 · id_val 11,483 · id_test 11,327 ·
val 19,915 · test 22,108. Worst-region accuracy excludes the "Other" region (as WILDS does).

## Method definitions (fixed so CLIP and DINOv2 match)
- LP: frozen-backbone features → multinomial logistic regression, C swept on id_val.
- FT: full fine-tune, randomly initialised head. AdamW, cosine schedule with warmup.
- LP-FT: FT initialised with the LP head, smaller LR (the LP-FT paper's recipe).
- WiSE-FT: θ(α) = (1-α)·θ0 + α·θ1, α ∈ {0, 0.1, …, 1}, applied to backbone and head.
  DINOv2: θ0 = pretrained backbone + LP head, θ1 = the LP-FT model (so α=1 is LP-FT).
  CLIP (Parthav): θ0 = zero-shot model; plus the LP-start variant for the starting-point
  comparison. Report α chosen on id_val and on val (OOD). Nothing is tuned on test.
- Same budget for all methods: equal epochs, same HP grid size, selection on id_val.
- Train-subset fallback: `--train_subset N`, stratified by class, fixed seed; eval splits
  stay full.

## Outputs
Every eval writes per-example predictions (`idx, split, y, pred, logits`) to
`outputs/<run>/preds_<split>.parquet`, so region/year/class analysis and bootstrap CIs
are post-hoc and never need a rerun.

## Work streams
A. Data (agent): download, convert to the contract, verify counts, record README.
B. Pipeline (agent): package `rft/` + tests + Kaggle/Colab notebook against the contract.
Then: upload compact data to Kaggle (needs my Kaggle account), smoke run, LP on Mac,
FT/LP-FT on Kaggle, WiSE sweeps, analysis.

## TA feedback on the proposal (2026-12-02)
- No course compute. Colab is fine. If VRAM runs short: lower batch size (with grad
  accumulation), LoRA, quantisation. ViT-B full FT should fit a 16 GB T4 with AMP and
  gradient checkpointing, so the order is: grad accumulation/checkpointing first, LoRA
  only if full FT can't fit. If LoRA is used it must be used for every method of that
  backbone, so the comparison stays fair.
- Wants an in-depth results analysis that isolates which parts of performance drift the
  most (years, classes, regions, ...) and gives likely reasons. Planned analysis:
  - per-year accuracy curves and per-region accuracy, ID vs OOD, for every method;
  - per-class ID→OOD drop, ranked; class×region table for the worst region;
  - label shift vs appearance shift: re-weight OOD accuracy to the training class prior
    (and to the training region mix) to see how much of the drop is just class/region
    frequency changing;
  - confusion pairs that appear or grow under shift;
  - training-set coverage (images per region/year/class) next to the error tables, as
    evidence for the reasons (e.g. under-represented regions, classes new in later years);
  - which of these drifts LP-FT / WiSE-FT actually reduce, and whether DINOv2 and CLIP
    differ.

## Open with Parthav
- Whether he has a loader/pipeline already; this repo is built so his CLIP side can plug in
  as another backbone.
- Confirm the WiSE-FT endpoint definition above.
