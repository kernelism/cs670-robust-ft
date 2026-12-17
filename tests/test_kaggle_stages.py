"""rft.kaggle_stages: scheduler semantics, resume/skip rules, WiSE theta1 checks and the checkpoint handoff."""
import json
import re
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

    def __call__(self, cmd, shell=True, **kw):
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

    def popen(self, cmd, shell=True, start_new_session=False, **kw):
        """subprocess.Popen stand-in for the GPU jobs: wait() runs the command like __call__."""
        fake = self
        self.sessions = getattr(self, "sessions", []) + [start_new_session]

        class P:
            pid = -1

            def wait(self, timeout=None):
                return fake(cmd).returncode
        return P()


def _patch(monkeypatch, fake):
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    return fake


def _done_run(ctx, run, eval_ckpt="final.pt"):
    d = Path(ctx.out) / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(dict(status="done", eval_ckpt=eval_ckpt)))
    for s in ks.EVAL_SPLITS:
        (d / f"preds_{s}.parquet").write_text("x")


def test_gpu_jobs_run_one_per_gpu_in_parallel_and_cpu_jobs_wait_for_their_deps(monkeypatch, tmp_path):
    fake = _Fake(delay=0.2)
    _patch(monkeypatch, fake)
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
    _patch(monkeypatch, fake)
    _done_run(ctx, run)   # no final.pt anywhere: finetune itself would retrain, the stage must not call it
    jobs = ks.with_eval(ctx, ks.ft_job(ctx, "satlas_swinv2b", "ft"))
    st = ks.run_jobs(jobs, ctx)
    assert st[run] == "already done" and st[f"wilds_eval_{run}"] == "done"
    assert fake.cmds == [f"python -m rft.wilds_eval --data_dir /d {ctx.out}/{run}"]


def test_incomplete_run_blocks_its_dependents_without_failing_the_stage(monkeypatch, tmp_path, capsys):
    ctx = _ctx(tmp_path)
    _patch(monkeypatch, _Fake())   # sweep exits 0 but run.json never says done (deadline)
    monkeypatch.setattr(ks, "plan", lambda stage, c: ks._ft_lpft_wise(c, "satlas_swinv2b", lp_dep=False))
    lp = Path(ctx.out) / "lp_satlas_swinv2b"
    lp.mkdir(parents=True)
    (lp / "head.pt").write_text("h")
    st = ks.run_stage("satA", ctx)
    lpft = ks.run_name("satlas_swinv2b", "lpft")
    assert st[lpft] == "incomplete" and st[f"wise_{lpft}"].startswith("blocked") and not ks.is_failure(
        st[f"wise_{lpft}"])
    assert "unfinished" in capsys.readouterr().out


def test_failed_job_is_reported_in_the_status_file_and_the_stage_still_ends_cleanly(monkeypatch, tmp_path, capsys):
    ctx = _ctx(tmp_path)
    fake = _Fake(effects={"bad": lambda: 3})
    _patch(monkeypatch, fake)
    monkeypatch.setattr(ks, "plan", lambda stage, c: [ks.Job("bad", "bad"), ks.Job("dep", "x", deps=("bad",)),
                                                      ks.Job("good", "good")])
    st = ks.run_stage("satA", ctx)   # no SystemExit: the kernel ends COMPLETE so --resume-from works
    assert any("good" in c for c in fake.cmds) and not any(c.endswith(" x") for c in fake.cmds)
    assert st["bad"].startswith("failed") and st["good"] == "done"
    assert "2 jobs failed: bad, dep" in capsys.readouterr().out
    rep = json.loads((Path(ctx.out) / "satA_status.json").read_text())
    assert rep["stage"] == "satA" and rep["failed"] == ["bad", "dep"]
    assert rep["jobs"]["bad"]["status"] == "failed (exit 3)" and rep["jobs"]["good"]["status"] == "done"
    assert isinstance(rep["jobs"]["good"]["hours"], float) and rep["jobs"]["dep"]["hours"] is None


def test_no_gpu_job_starts_inside_the_last_ten_minutes(monkeypatch, tmp_path):
    fake = _Fake()
    _patch(monkeypatch, fake)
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
    for run, files in {"ft_dinov3_vitl16_sat_lr3e-05_s1_nfn": ["last.pt"],      # unfinished -> resume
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
        "ft_dinov3_vitl16_sat_lr3e-05_s1_nfn/last.pt", "lpft_dinov3_vitl16_sat_lr3e-05_s1/final.pt"]
    # next version: RESUME_FROM copied them into /kaggle/working/checkpoints (+ an old-run dir that stays put)
    (work_ck / "ft_dinov2_vitb14_lr3e-05_s0").mkdir()
    (work_ck / "ft_dinov2_vitb14_lr3e-05_s0" / "best.pt").write_text("old")
    ctx2 = _ctx(tmp_path, ckpt=str(tmp_path / "scratch2" / "checkpoints"))
    moved = ks.adopt_checkpoints(ctx2)
    assert len(moved) == 2 and (Path(ctx2.ckpt) / "ft_dinov3_vitl16_sat_lr3e-05_s1_nfn" / "last.pt").exists()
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
        ks.plan("satC", _ctx(tmp_path, africa="dinov2_vitb14", robust="lpft"))
    with pytest.raises(SystemExit, match="SAT_ROBUST"):   # satC carries satB's leftovers over
        ks.plan("satC", _ctx(tmp_path, africa="clip_vitl14"))


def test_satB_preflight_needs_satAs_lp_head(tmp_path):
    with pytest.raises(SystemExit, match="resume-from"):
        ks.preflight("satB", _ctx(tmp_path, robust="lpft"))


# ------------------------------------------------------------------------------------------------ review fixes
def test_a_fresh_finetune_needs_an_hour_a_resumed_one_ten_minutes(monkeypatch, tmp_path):
    fake = _patch(monkeypatch, _Fake())
    ctx = _ctx(tmp_path, deadline=time.time() + 30 * 60)
    fresh = ks.ft_job(ctx, "satlas_swinv2b", "ft")
    resumed = ks.ft_job(ctx, "dinov3_vitl16_web", "ft")
    (Path(ctx.ckpt) / resumed.name).mkdir(parents=True)
    (Path(ctx.ckpt) / resumed.name / "last.pt").write_text("w")
    st = ks.run_jobs([fresh, resumed, ks.Job("wise_x", "wise x")], ctx)
    assert st[fresh.name] == "deferred"
    assert st[resumed.name] == "incomplete" and st["wise_x"] == "done"   # started (fake run: not done)
    assert not any("satlas" in c for c in fake.cmds)


def test_gpu_jobs_run_in_their_own_session_and_the_watchdog_kills_them_after_deadline_plus_grace(tmp_path):
    pidf = tmp_path / "child.pid"
    ctx = _ctx(tmp_path, deadline=time.time() - 15 * 60 + 1.0, gpus=("0",))   # deadline + 15 min is 1 s away
    hang = ks.Job("hang", f"sleep 60 & echo $! > {pidf}; wait")
    t0 = time.time()
    st = ks.run_jobs([hang, ks.Job("ev", "true", gpu=False, deps=("hang",))], ctx, min_start_minutes=-60,
                     poll_s=0.1)
    assert time.time() - t0 < 20
    assert st["hang"].startswith("killed") and not ks.is_failure(st["hang"]) and st["ev"].startswith("blocked")
    pid = int(pidf.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):   # the whole process group is gone, grandchild included
        import os
        os.kill(pid, 0)


def test_after_starting_a_job_the_scan_restarts_from_the_top_priority_job(monkeypatch, tmp_path):
    """A and B finish together; C starts on the first free GPU; the second must go to W (deps A, B), not D."""
    fake = _patch(monkeypatch, _Fake(effects={"run A": lambda: time.sleep(0.1), "run B": lambda: time.sleep(0.1),
                                              "run C": lambda: time.sleep(0.4), "run D": lambda: time.sleep(0.4),
                                              "run W": lambda: time.sleep(0.4)}))
    ctx = _ctx(tmp_path)

    def slow_ready():   # keeps the scheduler busy while both A and B finish
        time.sleep(0.3)
    jobs = [ks.Job("a", "run A"), ks.Job("b", "run B"), ks.Job("w", "run W", deps=("a", "b")),
            ks.Job("c", "run C", ready=slow_ready), ks.Job("d", "run D")]
    st = ks.run_jobs(jobs, ctx)
    assert set(st.values()) == {"done"}
    order = [c.split(" ", 1)[1] for c in fake.cmds]
    assert order.index("run W") < order.index("run D"), order


def _sim_satA(monkeypatch, tmp_path, hours):
    """satA plan with fake durations (seconds per simulated hour = S); returns [(start, gpu, job)]."""
    S, t0, log, done = 0.03, time.time(), [], set()
    ctx = _ctx(tmp_path)
    jobs = ks.plan("satA", ctx)
    for j in jobs:
        j.done, j.ready = (lambda n=j.name: n in done), None
        j.cmd = f"run {j.name}"

    class P:
        pid = -1

        def __init__(self, cmd, shell=True, start_new_session=False):
            self.cmd = cmd

        def wait(self, timeout=None):
            n = self.cmd.split()[-1]
            log.append(((time.time() - t0) / S, self.cmd.split()[0], n))
            time.sleep(hours(n) * S)
            done.add(n)
            return 0
    monkeypatch.setattr(subprocess, "Popen", P)
    monkeypatch.setattr(subprocess, "run", lambda cmd, shell=True, **kw: type("R", (), {"returncode": 0})())
    ks.run_jobs(jobs, ctx)
    return log


def test_sim_satA_wise_takes_the_gpu_freed_when_its_ft_and_lpft_finish_together(monkeypatch, tmp_path):
    def hours(n):
        return 0.3 if n.startswith(("features", "lp_")) else 3.5 if n.startswith(("ft_", "lpft_")) else 0.7
    log = _sim_satA(monkeypatch, tmp_path, hours)
    names = [n for _, _, n in log]
    sat_ft, sat_lpft = ks.run_name("dinov3_vitl16_sat", "ft"), ks.run_name("dinov3_vitl16_sat", "lpft")
    i = max(names.index(sat_ft), names.index(sat_lpft))
    assert set(names[i + 1:i + 3]) == {f"wise_{sat_lpft}", ks.run_name("dinov3_vitl16_web", "ft")}, names


def test_satA_satP_split_and_the_satB_priority_order(tmp_path):
    ctx = _ctx(tmp_path, robust="lpft")
    a = [j.name for j in ks.plan("satA", ctx)]
    assert not any("prithvi" in n for n in a) and any("satlas" in n for n in a)
    p = [j.name for j in ks.plan("satP", ctx) if j.gpu]
    pr = "prithvi_eo2_300m"
    assert p == ["features_" + pr, "lp_" + pr, ks.run_name(pr, "ft"), ks.run_name(pr, "lpft"),
                 "wise_" + ks.run_name(pr, "lpft")]
    b = [j.name for j in ks.plan("satB", ctx) if j.gpu]
    clip, sat, web, satlas = "clip_vitl14", "dinov3_vitl16_sat", "dinov3_vitl16_web", "satlas_swinv2b"
    a_ft = {ks.run_name(k, "ft") for k in ks.SATA_FULL}
    expect = [
        # a. the fixed (no feat_norm) FT, seed 0, of both DINOv3s
        f"ft_{web}_lr3e-05_s0_nfn", f"ft_{sat}_lr3e-05_s0_nfn",
        # b. CLIP-L: zero-shot head + eval, features, LP, ft_zs (the leaderboard ERM anchor)
        f"zshead_{clip}", f"zeroshot_{clip}", f"features_{clip}", f"lp_{clip}", ks.run_name(clip, "ft_zs"),
        # c. satA carry-over (features/LP done; DINOv3-web WiSE; Satlas LP-FT/WiSE), without satA's FT runs
        *[n for n in (j.name for j in ks.plan("satA", ctx) if j.gpu) if n not in a_ft],
        # d. Satlas fixed FT
        f"ft_{satlas}_lr3e-05_s0_nfn",
        # e. SkyCLIP, RemoteCLIP: zero-shot head + eval, features, LP
        *[n for k in ("skyclip_vitl14", "remoteclip_vitl14") for n in (f"zshead_{k}", f"zeroshot_{k}", f"features_{k}",
                                                                       f"lp_{k}")],
        # f. CLIP-L random-head FT (fixed), LP-FT, WiSE (LP start), wise_zs
        f"ft_{clip}_lr3e-05_s0_nfn", ks.run_name(clip, "lpft"), "wise_" + ks.run_name(clip, "lpft"),
        "wise_" + ks.run_name(clip, "ft_zs"),
        # g. DINOv3-sat seeds 1-2 (fixed FT, then the robust variant), last
        f"ft_{sat}_lr3e-05_s1_nfn", f"ft_{sat}_lr3e-05_s2_nfn", ks.run_name(sat, "lpft", 1), ks.run_name(sat, "lpft", 2)]
    assert b == expect
    # every GPU job has its wilds_eval right after it in the full plan (FT included)
    full = [j.name for j in ks.plan("satB", ctx)]
    for n in (f"ft_{web}_lr3e-05_s0_nfn", f"ft_{sat}_lr3e-05_s0_nfn", f"ft_{satlas}_lr3e-05_s0_nfn"):
        assert full[full.index(n) + 1] == f"wilds_eval_{n}"
    # --clip-full adds keys after CLIP-L's family and before DINOv3-sat seeds 1-2; clip_vitl14 is always fully treated
    b2 = [j.name for j in ks.plan("satB", _ctx(tmp_path, robust="wise", clip_full=("remoteclip_vitl14",)))]
    for k in ("clip_vitl14", "remoteclip_vitl14"):
        for m in ("ft", "ft_zs", "lpft"):
            assert ks.run_name(k, m) in b2
    assert b2.index(ks.run_name("remoteclip_vitl14", "ft")) > b2.index("wise_" + ks.run_name(clip, "ft_zs"))
    assert b2.index(ks.run_name("remoteclip_vitl14", "ft")) < b2.index(ks.run_name(sat, "ft", 1))
    assert b2[-1] == f"wilds_eval_wise_{ks.run_name(sat, 'lpft', 2)}"   # robust=wise: seeds 1-2 WiSE last
    assert not any(n.startswith(("ft_skyclip", "lpft_skyclip")) for n in b2)
    # satC: its reweighted fixed FT first, then satB's jobs (which include satA's leftovers)
    c = [j.name for j in ks.plan("satC", _ctx(tmp_path, robust="lpft", africa="satlas_swinv2b")) if j.gpu]
    assert c == ["ft_satlas_swinv2b_lr3e-05_s0_nfn_rwrc", "features_satlas_swinv2b_r512", "lp_satlas_swinv2b_r512"] + b
    assert ks.run_name("satlas_swinv2b", "ft", loss_weights="region_class") == c[0]


BROKEN_FT = re.compile(r"^(wilds_eval_)?ft_(%s)_lr[^_]+_s\d+(_rwrc)?$" % "|".join(ks.SAT_KEYS))


@pytest.mark.parametrize("stage", ["satA", "satB", "satC", "satP"])
@pytest.mark.parametrize("africa", ks.SAT_KEYS)
def test_the_broken_feat_norm_ft_runs_are_never_scheduled(tmp_path, stage, africa):
    ctx = _ctx(tmp_path, robust="wise", africa=africa, clip_full=("remoteclip_vitl14", "skyclip_vitl14"))
    jobs = ks.plan(stage, ctx)
    assert not [j.name for j in jobs if BROKEN_FT.match(j.name)]
    ft = [j for j in jobs if j.name.startswith("ft_") and not j.name.startswith("ft_zs_")]
    assert ft and all("_nfn" in j.name for j in ft)
    assert not any("--feat_norm" in j.cmd for j in jobs)   # the effective value comes from the config


def test_satC_preflight_looks_for_the_fixed_africa_base_ft(tmp_path, capsys):
    ctx = _ctx(tmp_path, robust="lpft", africa="dinov3_vitl16_sat")
    ks.preflight("satC", ctx)
    assert "ft_dinov3_vitl16_sat_lr3e-05_s0_nfn " in capsys.readouterr().out
    _done_run(ctx, "ft_dinov3_vitl16_sat_lr3e-05_s0_nfn")
    ks.preflight("satC", ctx)
    assert "no finished plain FT" not in capsys.readouterr().out


def test_adopt_drops_the_broken_feat_norm_ft_checkpoints(tmp_path, capsys):
    ctx = _ctx(tmp_path)
    work_ck = Path(ctx.work) / "checkpoints"
    for run in ("ft_satlas_swinv2b_lr3e-05_s0", "ft_satlas_swinv2b_lr3e-05_s0_nfn", "lpft_satlas_swinv2b_lr3e-05_s0",
                "ft_dinov3_vitl16_web_lr3e-05_s0_rwrc"):
        (work_ck / run).mkdir(parents=True)
        (work_ck / run / "last.pt").write_text(run)
    moved = ks.adopt_checkpoints(ctx)
    assert sorted(Path(m).parent.name for m in moved) == ["ft_satlas_swinv2b_lr3e-05_s0_nfn",
                                                          "lpft_satlas_swinv2b_lr3e-05_s0"]
    assert not (Path(ctx.ckpt) / "ft_satlas_swinv2b_lr3e-05_s0").exists()
    assert not (work_ck / "ft_satlas_swinv2b_lr3e-05_s0").exists()   # not handed off again either
    assert "ft_satlas_swinv2b_lr3e-05_s0" in capsys.readouterr().out


def test_clip_features_wait_for_the_zero_shot_head_download(tmp_path):
    jobs = {j.name: j for j in ks.plan("satB", _ctx(tmp_path, robust="lpft"))}
    for k in ("clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14"):
        f = jobs[f"features_{k}"]
        assert f.deps == (f"zshead_{k}",) and f.always   # runs even if the zero-shot head failed


def test_satB_handoff_keeps_satAs_pending_wise_theta1_and_unfinished_last_pt(tmp_path):
    ctx = _ctx(tmp_path, robust="lpft")
    jobs = ks.plan("satB", ctx)
    lpft = ks.run_name("satlas_swinv2b", "lpft")
    ck = Path(ctx.ckpt)
    (ck / lpft).mkdir(parents=True)
    (ck / lpft / "final.pt").write_text("w")
    ft_web = ks.run_name("dinov3_vitl16_web", "ft")
    (ck / ft_web).mkdir(parents=True)
    (ck / ft_web / "last.pt").write_text("w")
    copied = ks.handoff(jobs, {f"wise_{lpft}": "deferred"}, ctx)
    assert sorted(str(Path(c).relative_to(Path(ctx.work) / "checkpoints")) for c in copied) == [
        f"{ft_web}/last.pt", f"{lpft}/final.pt"]


def test_run_stage_preflights_before_adopting_and_always_hands_off(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ks, "adopt_checkpoints", lambda c: calls.append("adopt") or [])
    monkeypatch.setattr(ks, "handoff", lambda jobs, st, c: calls.append("handoff") or [])
    with pytest.raises(SystemExit, match="resume-from"):
        ks.run_stage("satB", _ctx(tmp_path, robust="lpft"))
    assert calls == []   # a failed preflight touches nothing

    def boom(jobs, ctx, **kw):
        raise RuntimeError("scheduler bug")
    monkeypatch.setattr(ks, "run_jobs", boom)
    with pytest.raises(RuntimeError, match="scheduler bug"):
        ks.run_stage("satA", _ctx(tmp_path))
    assert calls == ["adopt", "handoff"]


# ---- satC: Satlas LP @512 ---------------------------------------------------------------------------------------
def _plan_hash(jobs):
    import hashlib

    dump = json.dumps([[j.name, j.cmd, j.gpu, list(j.deps), j.always, j.ckpt_needed, j.resume_ckpt] for j in jobs])
    return len(jobs), hashlib.sha256(dump.encode()).hexdigest()


def _fixed_ctx(**kw):
    return ks.Ctx(**dict(data="/d", out="/o", ckpt="/c", feat="/f", work="/w", logs=None, deadline=1.7e9, **kw))


def test_satB_plan_and_satC_carry_over_are_byte_identical_to_f4055b7():
    """Snapshot of (name, cmd, gpu, deps, always, ckpt_needed, resume_ckpt) per job from f4055b7 (satB running)."""
    assert _plan_hash(ks.plan("satB", _fixed_ctx(robust="lpft"))) == (
        63, "c272f5a19fa5edfe9a01ec20f2f21fb8163003bad4a7d9ae55c76b8d7de05afd")
    assert _plan_hash(ks.plan("satB", _fixed_ctx(robust="wise", clip_full=("remoteclip_vitl14", "skyclip_vitl14")))) == (
        87, "d56fe09820e0803c2cc40ba608ce05ef1b13399f061726b6342c26d06bbfa6b4")
    c = [j for j in ks.plan("satC", _fixed_ctx(robust="lpft", africa="dinov3_vitl16_sat")) if "_r512" not in j.name]
    assert _plan_hash(c) == (65, "dc264e01f97c4814b286f42eea8f963f2bb7e725b4f4a1ecae5e92457e302491")


def test_satC_runs_the_satlas_512_lp_right_after_the_africa_ft(tmp_path):
    ctx = _ctx(tmp_path, robust="lpft", africa="dinov3_vitl16_sat")
    jobs = ks.plan("satC", ctx)
    names = [j.name for j in jobs]
    rw = ks.run_name("dinov3_vitl16_sat", "ft", loss_weights="region_class")
    assert names[:5] == [rw, f"wilds_eval_{rw}", "features_satlas_swinv2b_r512", "lp_satlas_swinv2b_r512",
                         "wilds_eval_lp_satlas_swinv2b_r512"]
    f, lp, ev = (next(j for j in jobs if j.name == n) for n in names[2:5])
    assert f.gpu and lp.gpu and not ev.gpu
    assert lp.deps == (f.name,) and ev.deps == (lp.name,)
    assert f"--out {ctx.feat}/satlas_swinv2b_r512 " in f.cmd and " --input_size 512" in f.cmd
    assert f" --batch_size {ks.HIRES_EVAL_BS}" in f.cmd and ks.HIRES_EVAL_BS <= 32
    assert f"--weights_log {ctx.out}/weights/satlas_swinv2b_r512.json" in f.cmd
    assert f"--features_dir {ctx.feat}/satlas_swinv2b_r512 " in lp.cmd and lp.cmd.endswith(" --input_size 512")
    assert "--config configs/satlas_swinv2b.yaml" in lp.cmd   # same L-BFGS recipe as the 256 LP
    assert ev.cmd.endswith(f" {ctx.out}/lp_satlas_swinv2b_r512")
    # no collision with the default-size Satlas features / LP (satA's, carried over in satB)
    base_f, base_lp = (next(j for j in jobs if j.name == n) for n in ("features_satlas_swinv2b", "lp_satlas_swinv2b"))
    assert "--input_size" not in base_f.cmd + base_lp.cmd and f"--out {ctx.feat}/satlas_swinv2b " in base_f.cmd
    assert f"--batch_size" not in base_f.cmd and f"{ctx.out}/weights/satlas_swinv2b.json" in base_f.cmd


def test_the_512_jobs_are_not_done_because_the_256_lp_is(tmp_path):
    ctx = _ctx(tmp_path, robust="lpft", africa="dinov3_vitl16_sat")
    f, lp = ks.features_job(ctx, "satlas_swinv2b", input_size=512), ks.lp_job(ctx, "satlas_swinv2b", input_size=512)
    d = Path(ctx.out) / "lp_satlas_swinv2b"
    d.mkdir(parents=True)
    (d / "head.pt").write_text("h")
    (d / "run.json").write_text("{}")
    assert ks.features_job(ctx, "satlas_swinv2b").done() and not f.done() and not lp.done()
    d = Path(ctx.out) / "lp_satlas_swinv2b_r512"
    d.mkdir(parents=True)
    (d / "head.pt").write_text("h")
    (d / "run.json").write_text("{}")
    assert f.done() and lp.done()
