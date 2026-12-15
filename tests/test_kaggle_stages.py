"""rft.kaggle_stages: scheduler semantics, resume/skip rules, WiSE theta1 checks and the checkpoint handoff."""
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rft import kaggle_stages as ks


def _ctx(tmp_path, **kw):
    d = dict(data="/d", out=str(tmp_path / "work" / "outputs"), ckpt=str(tmp_path / "scratch" / "checkpoints"),
             feat=str(tmp_path / "scratch" / "features"), work=str(tmp_path / "work"), logs=None, deadline=None)
    d.update(kw)
    return ks.Ctx(**d)


class _Fake:
    """subprocess.run stand-in: records commands; `effects[substr]` runs (side effect, returncode)."""

    def __init__(self, effects=None, delay=0.0):
        self.cmds, self.effects, self.delay, self.active, self.max_active = [], effects or {}, delay, 0, 0
        self.lock = threading.Lock()

    def __call__(self, cmd, shell=True):
        gpu = cmd.startswith("CUDA_VISIBLE_DEVICES=")   # CPU jobs run inline next to the GPU jobs
        with self.lock:
            self.cmds.append(cmd)
            self.active += gpu
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        rc = 0
        for sub, eff in self.effects.items():
            if sub in cmd:
                rc = eff() or 0
        with self.lock:
            self.active -= gpu

        class R:
            returncode = rc
        return R()


def _done_run(ctx, run, eval_ckpt="final.pt"):
    d = Path(ctx.out) / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(dict(status="done", eval_ckpt=eval_ckpt)))
    for s in ks.EVAL_SPLITS:
        (d / f"preds_{s}.parquet").write_text("x")


def test_gpu_jobs_run_one_per_gpu_in_parallel_and_cpu_jobs_wait_for_their_deps(monkeypatch, tmp_path):
    fake = _Fake(delay=0.2)
    monkeypatch.setattr(subprocess, "run", fake)
    ctx = _ctx(tmp_path)
    jobs = [ks.Job("a", "run a"), ks.Job("b", "run b"), ks.Job("c", "run c"),
            ks.Job("ev_a", "eval a", gpu=False, deps=("a",))]
    st = ks.run_jobs(jobs, ctx)
    assert st == dict(a="done", b="done", c="done", ev_a="done")
    assert fake.max_active == 2
    gpus = {c.split()[0] for c in fake.cmds if c.startswith("CUDA_VISIBLE_DEVICES")}
    assert gpus == {"CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES=1"}
    assert fake.cmds.index("eval a") > fake.cmds.index("CUDA_VISIBLE_DEVICES=0 run a")


def test_finished_runs_are_skipped_from_run_json_even_without_checkpoints(monkeypatch, tmp_path):
    ctx = _ctx(tmp_path)
    run = ks.run_name("satlas_swinv2b", "ft")
    fake = _Fake(effects={"rft.wilds_eval": lambda: (Path(ctx.out) / run / "wilds_eval.json").write_text("{}") and 0})
    monkeypatch.setattr(subprocess, "run", fake)
    _done_run(ctx, run)   # no final.pt anywhere: finetune itself would retrain, the stage must not call it
    jobs = ks.with_eval(ctx, ks.ft_job(ctx, "satlas_swinv2b", "ft"))
    st = ks.run_jobs(jobs, ctx)
    assert st[run] == "already done" and st[f"wilds_eval_{run}"] == "done"
    assert fake.cmds == [f"python -m rft.wilds_eval --data_dir /d {ctx.out}/{run}"]


def test_incomplete_run_blocks_its_dependents_without_failing_the_stage(monkeypatch, tmp_path, capsys):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(subprocess, "run", _Fake())   # sweep exits 0 but run.json never says done (deadline)
    monkeypatch.setattr(ks, "plan", lambda stage, c: ks._ft_lpft_wise(c, "satlas_swinv2b", lp_dep=False))
    lp = Path(ctx.out) / "lp_satlas_swinv2b"
    lp.mkdir(parents=True)
    (lp / "head.pt").write_text("h")
    st = ks.run_stage("satA", ctx)
    lpft = ks.run_name("satlas_swinv2b", "lpft")
    assert st[lpft] == "incomplete" and st[f"wise_{lpft}"].startswith("blocked") and not ks.is_failure(
        st[f"wise_{lpft}"])
    assert "unfinished" in capsys.readouterr().out


def test_failed_job_fails_the_stage_after_the_others_ran(monkeypatch, tmp_path):
    ctx = _ctx(tmp_path)
    fake = _Fake(effects={"bad": lambda: 3})
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(ks, "plan", lambda stage, c: [ks.Job("bad", "bad"), ks.Job("dep", "x", deps=("bad",)),
                                                      ks.Job("good", "good")])
    with pytest.raises(SystemExit, match="2 jobs failed: bad, dep"):
        ks.run_stage("satA", ctx)
    assert any("good" in c for c in fake.cmds) and not any(c.endswith(" x") for c in fake.cmds)


def test_no_gpu_job_starts_inside_the_last_ten_minutes(monkeypatch, tmp_path):
    fake = _Fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ctx = _ctx(tmp_path, deadline=time.time() + 5 * 60)
    st = ks.run_jobs([ks.Job("a", "a"), ks.Job("ev", "ev", gpu=False, deps=("a",))], ctx)
    assert st["a"] == "deferred" and st["ev"].startswith("blocked") and fake.cmds == []


def test_wise_theta1_must_be_the_runs_evaluated_checkpoint(monkeypatch, tmp_path):
    ctx = _ctx(tmp_path)
    lpft = ks.run_name("dinov3_vitl16_sat", "lpft")
    head = f"{ctx.out}/lp_dinov3_vitl16_sat/head.pt"
    w = ks.wise_job(ctx, "dinov3_vitl16_sat", lpft, head)
    assert w.cmd.split("--ft_ckpt ")[1].split()[0] == f"{ctx.ckpt}/{lpft}/final.pt"   # keep: last
    assert "not done" in w.ready()
    _done_run(ctx, lpft, eval_ckpt="best.pt")
    assert "evaluated with best.pt" in w.ready()
    _done_run(ctx, lpft, eval_ckpt="final.pt")
    Path(head).parent.mkdir(parents=True)
    Path(head).write_text("h")
    assert "missing" in w.ready()
    (Path(ctx.ckpt) / lpft).mkdir(parents=True)
    (Path(ctx.ckpt) / lpft / "final.pt").write_text("w")
    assert w.ready() is None
    # old configs keep best.pt
    assert ks.eval_ckpt_name("dinov2_vitb14") == "best.pt" and ks.eval_ckpt_name("clip_vitl14") == "final.pt"


def test_handoff_keeps_last_pt_and_pending_wise_theta1_then_the_next_version_adopts_them(tmp_path):
    ctx = _ctx(tmp_path)
    ck = Path(ctx.ckpt)
    for run, files in {"ft_dinov3_vitl16_sat_lr3e-05_s1": ["last.pt"],          # unfinished -> resume
                       "lpft_dinov3_vitl16_sat_lr3e-05_s1": ["final.pt"],       # its WiSE not done -> keep
                       "lpft_satlas_swinv2b_lr3e-05_s0": ["final.pt"],          # WiSE done -> drop
                       "ft_satlas_swinv2b_lr3e-05_s0": ["final.pt"]}.items():   # plain FT done -> drop
        (ck / run).mkdir(parents=True)
        for f in files:
            (ck / run / f).write_text(run + f)
    w1 = ks.wise_job(ctx, "dinov3_vitl16_sat", "lpft_dinov3_vitl16_sat_lr3e-05_s1", "h")
    w2 = ks.wise_job(ctx, "satlas_swinv2b", "lpft_satlas_swinv2b_lr3e-05_s0", "h")
    copied = ks.handoff([w1, w2], {w1.name: "deferred", w2.name: "done"}, ctx)
    work_ck = Path(ctx.work) / "checkpoints"
    assert sorted(str(Path(c).relative_to(work_ck)) for c in copied) == [
        "ft_dinov3_vitl16_sat_lr3e-05_s1/last.pt", "lpft_dinov3_vitl16_sat_lr3e-05_s1/final.pt"]
    # next version: RESUME_FROM copied them into /kaggle/working/checkpoints (+ an old-run dir that stays put)
    (work_ck / "ft_dinov2_vitb14_lr3e-05_s0").mkdir()
    (work_ck / "ft_dinov2_vitb14_lr3e-05_s0" / "best.pt").write_text("old")
    ctx2 = _ctx(tmp_path, ckpt=str(tmp_path / "scratch2" / "checkpoints"))
    moved = ks.adopt_checkpoints(ctx2)
    assert len(moved) == 2 and (Path(ctx2.ckpt) / "ft_dinov3_vitl16_sat_lr3e-05_s1" / "last.pt").exists()
    assert sorted(p.name for p in work_ck.iterdir()) == ["ft_dinov2_vitb14_lr3e-05_s0"]


def test_features_are_skipped_once_their_lp_is_done(tmp_path):
    ctx = _ctx(tmp_path)
    f = ks.features_job(ctx, "dinov3_vitl16_web")
    assert not f.done()
    lp = Path(ctx.out) / "lp_dinov3_vitl16_web"
    lp.mkdir(parents=True)
    (lp / "head.pt").write_text("h")
    (lp / "run.json").write_text("{}")
    assert f.done()


def test_plans_reference_only_their_own_jobs_and_validate_parameters(tmp_path):
    ctx = _ctx(tmp_path, robust="wise", africa="clip_vitl14")
    for stage in ks.SAT_STAGES:
        assert ks.plan(stage, ctx)
    with pytest.raises(SystemExit, match="SAT_ROBUST"):
        ks.plan("satB", _ctx(tmp_path))
    with pytest.raises(SystemExit, match="AFRICA_BACKBONE"):
        ks.plan("satC", _ctx(tmp_path, africa="dinov2_vitb14"))


def test_satB_preflight_needs_satAs_lp_head(tmp_path):
    with pytest.raises(SystemExit, match="resume-from"):
        ks.preflight("satB", _ctx(tmp_path, robust="lpft"))
