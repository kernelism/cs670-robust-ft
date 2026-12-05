# What Arjun needs to match (CLIP ↔ DINOv2)

1. **Splits.** FMoW-WILDS v1.1 `official` split, unmodified: train 76,863 / id_val 11,483 / id_test 11,327 / val (OOD) 19,915 / test (OOD) 22,108. Check that your split sizes match these.
2. **wilds 2.0.1 + pandas 2 bug.** Loading FMoW crashes on mixed timestamp formats. Use `clip_fmow.load_wilds()`, which parses timestamps as ISO8601 and gives the same splits.
3. **Metrics.**
   - Report ID test avg, OOD test avg, OOD worst-region and OOD worst-year.
   - Worst-region **excludes "Other"**, as the WILDS evaluator does.
   - Worst-year is the minimum over years present in OOD test (2016, 2017).
   - Run `clip_fmow.py crosscheck` on your preds to confirm you match `dataset.eval()`. It includes a torch_scatter-free patch.
4. **Prediction format.** Save `out/preds/<run>.npz` with keys `id_val, id_test, val, test` (int class index, WILDS order). Then `analyze` and `report/make_report_assets.py` work unchanged on your runs. Rename the family keys for DINOv2.
5. **Selection rules.**
   - LP weight decay is chosen on ID val.
   - WiSE α is chosen on **ID val** (headline), and the OOD-val α is reported separately.
   - Nothing is tuned on either test split.
   - The α grid is {0, 0.2, 0.4, 0.5, 0.6, 0.8, 1}. Use the same grid.
6. **How the LP start is defined.**
   - Use L-BFGS multinomial logistic regression on **L2-normalised frozen features** of the **full train split**, with the eval transform (resize + center crop, no augmentation).
   - Use 300 iterations, zero init, and L2 penalty `wd * ||W||²` with wd ∈ {0, 1e-7, 1e-6, 1e-5, 1e-4} chosen on ID val.
   - For CLIP the features are the projected 512-d image embedding. For DINOv2, use the CLS token (768-d), normalised the same way.
   - The LP head is the start point for both LP-FT and WiSE-FT (LP start). WiSE interpolates **encoder and head** between the LP model (frozen pretrained encoder + LP head) and the LP-FT endpoint.
7. **Fine-tuning recipe.**
   - AdamW, lr 3e-5, wd 0.1, 300 warm-up steps then cosine, effective batch 128, 5 epochs, last epoch kept, grad-clip 1.0, bf16 autocast.
   - Augmentation is RandomResizedCrop(224, scale 0.5–1) plus horizontal flip.
   - The model keeps the L2 normalisation of features before the head; keep that for DINOv2 too, or say clearly that you didn't.
   - The recipe was **not swept** for CLIP. If you sweep anything for DINOv2, the comparison is no longer equal-budget, so either don't sweep, or sweep CLIP too.
8. **Seeds and CIs.** Use seeds 0, 1, 2 and report mean ± std. Bootstrap CIs use seed 0, 1,000 resamples stratified by region.
9. **What to look at in your half (for the shared analysis).**
   - For CLIP, Africa is the worst region for every adapted model, about 24 points below the next region. Much of the "2017 drop" is the shift of the region mix toward Africa (7% → 24% of images).
   - The linear probe on *frozen* CLIP features already sends 54% of African single-unit houses to "place of worship". Check whether DINOv2's linear probe shows the same pattern. If it does, that supports a label-prior explanation (training-set Africa is 36% place of worship) rather than a backbone-specific one.
10. **Image resolution.** CLIP uses 224×224 at patch 16. DINOv2 ViT-B/14 at 224 gives a 16×16 patch grid; 224 is fine, but keep the same crop for both models.
