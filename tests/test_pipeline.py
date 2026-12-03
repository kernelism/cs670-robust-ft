"""End-to-end on CPU with the tiny ViT: features -> LP -> FT -> LP-FT -> WiSE -> analysis, via the CLIs."""
import json

import numpy as np
import pandas as pd

from rft import analysis, features, finetune, linear_probe, wise


def test_full_pipeline_end_to_end(contract, tmp_path):
    out, ck, fdir = tmp_path / "outputs", tmp_path / "ckpt", tmp_path / "features" / "test_vit"
    common = ["--data_dir", str(contract), "--num_classes", "4", "--device", "cpu", "--num_workers", "0"]

    features.main(["--backbone", "test_vit", "--out", str(fdir), "--batch_size", "16", *common])
    for s in ["train", "id_val", "id_test", "val", "test"]:
        assert (fdir / f"{s}.npy").exists()

    linear_probe.main(["--backbone", "test_vit", "--features_dir", str(fdir), "--out_dir", str(out),
                       "--data_dir", str(contract), "--Cs", "0.01", "1", "--run", "lp"])
    head = out / "lp" / "head.pt"
    assert head.exists() and len(list((out / "lp").glob("preds_*.parquet"))) == 5

    ft_common = ["--backbone", "test_vit", "--out_dir", str(out), "--ckpt_dir", str(ck), "--epochs", "2",
                 "--batch_size", "8", "--effective_batch", "16", "--warmup_steps", "1", *common]
    finetune.main([*ft_common, "--method", "ft", "--lr", "1e-3", "--run", "ft"])
    finetune.main([*ft_common, "--method", "lpft", "--lr", "3e-4", "--init_head", str(head), "--run", "lpft"])
    lpft_meta = json.loads((out / "lpft" / "run.json").read_text())
    assert lpft_meta["method"] == "lpft"
    assert lpft_meta["init_head_hash"] == json.loads((out / "lp" / "run.json").read_text())["head_hash"]

    wise.main(["--backbone", "test_vit", "--lp_head", str(head), "--ft_ckpt", str(ck / "lpft" / "best.pt"),
               "--run", "wise_lpft", "--out_dir", str(out), "--alphas", "0", "0.5", "1", *common])

    # WiSE alpha=0 (pretrained backbone + LP head, run on images) == LP preds computed from cached features
    a0 = pd.read_parquet(out / "wise_lpft" / "a0.0" / "preds_test.parquet").sort_values("idx")
    lp = pd.read_parquet(out / "lp" / "preds_test.parquet").sort_values("idx")
    assert (a0.pred.to_numpy() == lp.pred.to_numpy()).all()
    assert np.allclose(np.stack(a0.logits), np.stack(lp.logits), atol=1e-3)
    a0_meta = json.loads((out / "wise_lpft" / "a0.0" / "run.json").read_text())
    assert a0_meta["lp_agreement_id_val"] >= 0.99
    # alpha=1 == the LP-FT model's own preds
    a1 = pd.read_parquet(out / "wise_lpft" / "a1.0" / "preds_test.parquet").sort_values("idx")
    lpft = pd.read_parquet(out / "lpft" / "preds_test.parquet").sort_values("idx")
    assert np.allclose(np.stack(a1.logits), np.stack(lpft.logits), atol=1e-4)

    an = tmp_path / "analysis"
    analysis.main(["--outputs", str(out), "--data_dir", str(contract), "--out", str(an), "--n_boot", "50"])
    runs = pd.read_csv(an / "runs.csv")
    assert set(runs.method) == {"lp", "ft", "lpft", "wise"}
    assert runs.ood_acc.notna().all() and runs.worst_region_ood.notna().all()
    assert (runs.worst_region_ood_name != "Other").all()
    assert (an / "figures" / "wise_curve_wise_lpft.png").exists()
