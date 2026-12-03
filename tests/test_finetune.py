import json

import pytest
import torch

from rft.finetune import main as finetune_main
from rft.finetune import make_lr_lambda, setup_model
from rft.models import build_classifier, save_head

EVAL = ["id_val", "test"]


def _args(contract, tmp_path, run, *extra):
    return [
        "--backbone", "test_vit", "--data_dir", str(contract), "--run", run,
        "--out_dir", str(tmp_path / "outputs"), "--ckpt_dir", str(tmp_path / "ckpt"),
        "--num_classes", "4", "--device", "cpu", "--num_workers", "0",
        "--lr", "1e-3", "--epochs", "2", "--batch_size", "8", "--effective_batch", "16",
        "--warmup_steps", "1", "--eval_splits", *EVAL, *extra,
    ]


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def test_ft_writes_checkpoints_preds_and_run_metadata(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "ft"))
    ck = tmp_path / "ckpt" / "ft"
    for f in ["best.pt", "final.pt"]:
        assert (ck / f).exists()
    assert not (ck / "last.pt").exists()  # resume state (weights + AdamW, ~1 GB for ViT-B) dropped once done
    out = tmp_path / "outputs" / "ft"
    for s in EVAL:
        assert (out / f"preds_{s}.parquet").exists()
    meta = json.loads((out / "run.json").read_text())
    assert meta["method"] == "ft" and meta["status"] == "done"
    assert len(meta["history"]) == 2 and meta["best_epoch"] in (1, 2)
    assert meta["effective_batch"] == 16 and meta["accum_steps"] == 2


def test_lpft_model_starts_from_the_lp_head(tmp_path):
    torch.manual_seed(0)
    w, b = torch.randn(4, 64), torch.randn(4)
    p = save_head(tmp_path / "h.pt", w, b, backbone="test_vit")
    m = setup_model(dict(backbone="test_vit", num_classes=4, init_head=str(p), seed=0))
    assert torch.equal(m.head.weight.data, w) and torch.equal(m.head.bias.data, b)


def test_ft_head_is_random_and_seeded():
    a = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=0))
    b = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=0))
    c = setup_model(dict(backbone="test_vit", num_classes=4, init_head=None, seed=1))
    assert torch.equal(a.head.weight, b.head.weight) and not torch.equal(a.head.weight, c.head.weight)
    assert torch.equal(a.backbone.patch_embed.proj.weight, c.backbone.patch_embed.proj.weight)  # same "pretrained" init


def test_resume_after_killed_session_matches_uninterrupted(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "straight"))
    finetune_main(_args(contract, tmp_path, "resumed", "--stop_after_epochs", "1"))
    first = json.loads((tmp_path / "outputs" / "resumed" / "run.json").read_text())
    assert first["status"] == "incomplete" and not (tmp_path / "ckpt" / "resumed" / "final.pt").exists()
    finetune_main(_args(contract, tmp_path, "resumed"))
    a = _weights(tmp_path / "ckpt" / "straight" / "final.pt")
    b = _weights(tmp_path / "ckpt" / "resumed" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k


def test_finished_run_is_not_retrained(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "once", "--epochs", "1"))
    t = (tmp_path / "ckpt" / "once" / "final.pt").stat().st_mtime_ns
    finetune_main(_args(contract, tmp_path, "once", "--epochs", "1"))
    assert (tmp_path / "ckpt" / "once" / "final.pt").stat().st_mtime_ns == t


@pytest.mark.parametrize("micro", ["8", "4"])
def test_grad_accumulation_keeps_effective_batch(contract, tmp_path, micro):
    base = _args(contract, tmp_path, "full", "--epochs", "1", "--batch_size", "16")
    finetune_main(base)
    finetune_main(_args(contract, tmp_path, f"micro{micro}", "--epochs", "1", "--batch_size", micro))
    a = _weights(tmp_path / "ckpt" / "full" / "final.pt")
    b = _weights(tmp_path / "ckpt" / f"micro{micro}" / "final.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k


def test_effective_batch_must_be_a_multiple_of_micro_batch(contract, tmp_path):
    with pytest.raises(SystemExit):
        finetune_main(_args(contract, tmp_path, "bad", "--batch_size", "6"))


def test_lr_schedule_warms_up_then_cosine_decays():
    f = make_lr_lambda(warmup=10, total=110)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.5, abs=0.02)
    assert f(109) < 0.01


def test_keep_last_keeps_the_resume_state(contract, tmp_path):
    finetune_main(_args(contract, tmp_path, "kl", "--epochs", "1", "--keep_last"))
    assert (tmp_path / "ckpt" / "kl" / "last.pt").exists()
