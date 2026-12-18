# CLIP ViT-B/16 half (Parthav Elangovan)

Snapshot of his Round-1 CLIP outputs at commit d8fedc9 (2026-12-04) of github.com/Asphar0057/cs670-robust-finetuning-fmow.
`rft/cross_backbone.py` and the report's Round-1 tables (`report/make_assets.py`) read these files.
- `preds/<run>.npz`: keys id_val, id_test, val, test. Predicted class index per example, in WILDS split order.
- `results/`: output of his `clip_fmow.py analyze`.
- `report/`: his CSVs, notes and reproducibility details.

The pipeline code now lives in this repo under `round1_clip/` (his repo imported with its history).
His later outputs (2026-12-05: lr grid, 3-seed random-head FT) are in `round1_clip/out`; they are not part of this snapshot.
