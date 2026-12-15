"""Kaggle stages of the satellite round: session0, satA, satB, satC (docs/superpowers/plans/2026-12-15-...).

The notebook's stage cell (scripts/make_notebooks.py) calls `run_stage(stage, ctx)`. A stage is a list of jobs in
priority order with dependencies; `run_jobs` keeps one GPU job per GPU (T4 x2) and runs the CPU jobs (wilds_eval,
merges) in between. Every command goes through `subprocess.run(<shell string>, shell=True)`, so a dry run
(`scripts/kaggle_api.py launch --dry-run`, tests) records every command without running anything.

  session0  smoke_backbones on CUDA for the six backbones (one process per GPU): micro 32 then 16 (+ grad
            checkpointing on OOM), AMP, img/s train + eval, peak memory, kNN-1 + zero-shot sanity, weight sha256
            -> outputs/session0.json.
  satA      DINOv3-sat, DINOv3-web, Satlas: features -> LP -> FT, LP-FT -> WiSE (LP head + LP-FT final.pt);
            Prithvi: features -> LP -> FT.
  satB      CLIP keys (clip_vitl14, skyclip_vitl14): features -> LP, zero-shot head -> zero-shot eval. Keys in
            CLIP_FULL (default clip_vitl14) also get FT (random head), ft_zs, LP-FT, WiSE (LP start) and wise_zs
            (zero-shot start). DINOv3-sat seeds 1-2: FT and the robust variant passed as SAT_ROBUST (lpft | wise).
  satC      Africa fix: FT with --loss_weights region_class (run name ..._rwrc) on AFRICA_BACKBONE.
Every finished run (LP, zero-shot, FT, each WiSE alpha) gets `python -m rft.wilds_eval`.

Matched-recipe configs keep the last epoch (keep: last), so a run's evaluated weights are final.pt (there is no
best.pt); the WiSE theta1 path follows the config's keep rule and is checked against the run's run.json eval_ckpt.
Micro-batch and grad checkpointing come from configs/<key>.yaml (batch_size, grad_checkpointing): the one place to
change after Session 0.

Time: every finetune job gets the stage's absolute --deadline through rft.sweep (stops cleanly before an epoch that
would end after it; resumable from last.pt); WiSE gets it too (stops before an alpha that would overrun); no GPU job
starts with under MIN_START_MINUTES left ("deferred").

Disk: checkpoints, features and weight caches live on SCRATCH (not saved by Kaggle). Finished runs are recognised
from outputs/<run>/run.json, never from a checkpoint, so nothing needs a finished run's weights except a WiSE that
has not run yet. At the end of a stage the checkpoints a later session needs are copied to
/kaggle/working/checkpoints/<run>/: last.pt of unfinished runs (to resume) and final.pt of finished runs whose WiSE is
not done. The next version (RESUME_FROM) copies them into /kaggle/working and `adopt_checkpoints` moves them back to
SCRATCH.
"""
from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
SAT_STAGES = ("session0", "satA", "satB", "satC")
SAT_KEYS = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "clip_vitl14",
            "skyclip_vitl14")
SATA_FULL = ("dinov3_vitl16_sat", "dinov3_vitl16_web", "satlas_swinv2b")   # LP, FT, LP-FT, WiSE
SATA_FT_ONLY = ("prithvi_eo2_300m",)                                         # LP, FT
CLIP_KEYS = ("clip_vitl14", "skyclip_vitl14")                                # satB: LP + zero-shot for each
CLIP_FULL_DEFAULT = ("clip_vitl14",)   # SkyCLIP's image tower is ~0.05% from CLIP-L's: no FT family for it
HEADLINE_KEY, HEADLINE_SEEDS = "dinov3_vitl16_sat", (1, 2)
ROBUST = ("lpft", "wise")
SESSION0_SPLIT = (("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b"),
                  ("prithvi_eo2_300m", "clip_vitl14", "skyclip_vitl14"))
SESSION0_MICRO = (32, 16)
SESSION0_STEPS = 20
EVAL_SPLITS = ("id_val", "id_test", "val", "test")
SPLITS = ("train",) + EVAL_SPLITS
MIN_START_MINUTES = 10
DONE = ("done", "already done")
TAIL_LINES = 40


@dataclass
class Ctx:
    data: str
    out: str
    ckpt: str            # checkpoints (SCRATCH on Kaggle)
    feat: str            # features (SCRATCH on Kaggle)
    work: str            # saved output root (/kaggle/working): handoff checkpoints go to <work>/checkpoints
    logs: str | None = None
    deadline: float | None = None
    extra: str = ""      # appended to every finetune command (after `--`)
    robust: str | None = None
    africa: str | None = None
    clip_full: tuple = CLIP_FULL_DEFAULT
    gpus: tuple = ("0", "1")
    dry_run: bool = False


@dataclass
class Job:
    name: str
    cmd: str
    gpu: bool = True
    deps: tuple = ()
    done: Callable[[], bool] | None = None     # results exist: skip before running, success check after
    ready: Callable[[], str | None] | None = None   # None, or why it cannot start (checked once deps are done)
    always: bool = False                       # run once deps finished, whatever their status
    ckpt_needed: str | None = None             # checkpoint a later session needs while this job is not done


# ------------------------------------------------------------------------------------------------ config helpers
def load_cfg(key: str) -> dict:
    from .utils import load_yaml

    p = ROOT / "configs" / f"{key}.yaml"
    if not p.exists():
        raise SystemExit(f"no config {p} for {key!r}")
    return load_yaml(p)


def run_name(key: str, method: str, seed: int = 0, loss_weights: str | None = None) -> str:
    """The run name rft.sweep / rft.finetune give this job (full train, the config's single lr)."""
    from .finetune import default_run_name

    cfg = load_cfg(key)
    return default_run_name(dict(method=method, backbone=key, lr=float(cfg["grids"][method]["lr"][0]), seed=int(seed),
                                 train_subset=None, lora_rank=cfg.get("lora_rank"),
                                 loss_weights=loss_weights or cfg.get("loss_weights")))


def eval_ckpt_name(key: str) -> str:
    """The checkpoint finetune evaluates (and WiSE must use as theta1): keep=last -> final.pt, keep=best -> best.pt."""
    return "final.pt" if load_cfg(key).get("keep", "best") == "last" else "best.pt"


def wise_alpha_dirs(ctx: Ctx, key: str, run: str) -> list[str]:
    from .wise import ALPHAS

    alphas = load_cfg(key).get("wise_alphas") or ALPHAS
    return [f"{ctx.out}/{run}/a{round(float(a), 4):.1f}" for a in alphas]


def _read_json(p) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def _preds_done(d, splits=EVAL_SPLITS) -> bool:
    return all((Path(d) / f"preds_{s}.parquet").exists() for s in splits)


def _run_done(ctx: Ctx, run: str) -> bool:
    d = Path(ctx.out) / run
    return _read_json(d / "run.json").get("status") == "done" and _preds_done(d)


# ------------------------------------------------------------------------------------------------ job builders
def _dl(ctx: Ctx) -> str:
    return f" --deadline {ctx.deadline:.0f}" if ctx.deadline else ""


def features_job(ctx: Ctx, key: str) -> Job:
    fdir = Path(ctx.feat) / key

    def done():   # cached features, or the LP they feed is already finished (features are not saved on Kaggle)
        lp = Path(ctx.out) / f"lp_{key}"
        return (all((fdir / f"{s}{x}.npy").exists() for s in SPLITS for x in ("", "_idx", "_y"))
                or ((lp / "head.pt").exists() and (lp / "run.json").exists()))
    return Job(f"features_{key}", f"python -m rft.features --backbone {key} --data_dir {ctx.data} --out {fdir} "
               f"--weights_log {ctx.out}/weights/{key}.json", done=done)


def lp_job(ctx: Ctx, key: str) -> Job:
    d = Path(ctx.out) / f"lp_{key}"
    return Job(f"lp_{key}", f"python -m rft.linear_probe --config configs/{key}.yaml --backbone {key} "
               f"--features_dir {ctx.feat}/{key} --data_dir {ctx.data} --out_dir {ctx.out}",
               deps=(f"features_{key}",), done=lambda: (d / "head.pt").exists() and (d / "run.json").exists())


def zs_head_path(ctx: Ctx, key: str) -> str:
    return f"{ctx.out}/zeroshot_{key}/head.pt"   # = the configs' zs_head template with out_dir = OUT


def zs_head_job(ctx: Ctx, key: str) -> Job:
    p = zs_head_path(ctx, key)
    return Job(f"zshead_{key}", f"python -m rft.zeroshot --backbone {key} --out {p}", done=lambda: Path(p).exists())


def zs_eval_job(ctx: Ctx, key: str) -> Job:
    d = Path(ctx.out) / f"zeroshot_{key}"
    return Job(f"zeroshot_{key}", f"python -m rft.evaluate --backbone {key} --run zeroshot_{key} "
               f"--head {zs_head_path(ctx, key)} --data_dir {ctx.data} --out_dir {ctx.out}",
               deps=(f"zshead_{key}",), done=lambda: (d / "run.json").exists() and _preds_done(d))


def ft_job(ctx: Ctx, key: str, method: str, seed: int = 0, loss_weights: str | None = None, deps=(),
           ready=None) -> Job:
    run = run_name(key, method, seed, loss_weights)
    lw = f" --loss_weights {loss_weights}" if loss_weights else ""
    extra = f" {ctx.extra.strip()}" if ctx.extra and ctx.extra.strip() else ""
    cmd = (f"python -m rft.sweep configs/{key}.yaml --method {method} --seeds {seed} --index 0{_dl(ctx)} -- "
           f"--data_dir {ctx.data} --out_dir {ctx.out} --ckpt_dir {ctx.ckpt}{lw}{extra}")
    return Job(run, cmd, deps=tuple(deps), done=lambda: _run_done(ctx, run), ready=ready)


def wise_job(ctx: Ctx, key: str, ft_run: str, head: str, deps=()) -> Job:
    run = f"wise_{ft_run}"
    ck_name = eval_ckpt_name(key)
    ck = f"{ctx.ckpt}/{ft_run}/{ck_name}"
    dirs = wise_alpha_dirs(ctx, key, run)

    def ready():
        info = _read_json(Path(ctx.out) / ft_run / "run.json")
        if info.get("status") != "done":
            return f"{ft_run} is not done (run.json status {info.get('status')})"
        if info.get("eval_ckpt", ck_name) != ck_name:
            return f"{ft_run} was evaluated with {info['eval_ckpt']}, expected {ck_name}"
        if not Path(head).exists():
            return f"theta0 head {head} missing"
        if not Path(ck).exists():
            return f"theta1 {ck} missing (not handed off from the previous session?)"
        return None
    cmd = (f"python -m rft.wise --config configs/{key}.yaml --backbone {key} --lp_head {head} --ft_ckpt {ck} "
           f"--run {run} --data_dir {ctx.data} --out_dir {ctx.out}{_dl(ctx)}")
    return Job(run, cmd, deps=tuple(deps), done=lambda: all(_preds_done(d) for d in dirs), ready=ready,
               ckpt_needed=ck)


def eval_job(ctx: Ctx, job: Job, dirs: list[str]) -> Job:
    return Job(f"wilds_eval_{job.name}", f"python -m rft.wilds_eval --data_dir {ctx.data} {' '.join(dirs)}",
               gpu=False, deps=(job.name,), done=lambda: all((Path(d) / "wilds_eval.json").exists() for d in dirs))


def with_eval(ctx: Ctx, job: Job, dirs: list[str] | None = None) -> list[Job]:
    return [job, eval_job(ctx, job, dirs or [f"{ctx.out}/{job.name}"])]


# ------------------------------------------------------------------------------------------------ stage plans
def plan_session0(ctx: Ctx) -> list[Job]:
    jobs, outs = [], []
    for i, keys in enumerate(SESSION0_SPLIT):
        out = f"{ctx.out}/session0_gpu{i}.json"
        outs.append(out)
        jobs.append(Job(f"smoke_gpu{i}", f"python scripts/smoke_backbones.py --device cuda --data_dir {ctx.data} "
                        f"--keys {' '.join(keys)} --micro {' '.join(map(str, SESSION0_MICRO))} "
                        f"--steps {SESSION0_STEPS} --eval_bs 128 --out {out}"))
    jobs.append(Job("session0_merge", f"python scripts/smoke_backbones.py --merge {' '.join(outs)} "
                    f"--out {ctx.out}/session0.json", gpu=False, deps=tuple(j.name for j in jobs), always=True))
    return jobs


def _cheap(ctx: Ctx, key: str) -> list[Job]:
    lp = lp_job(ctx, key)
    return [features_job(ctx, key), *with_eval(ctx, lp)]


def _ft_lpft_wise(ctx: Ctx, key: str, seed: int = 0, lp_dep: bool = True, ft: bool = True, lpft: bool = True,
                  wise: bool = True) -> list[Job]:
    jobs = []
    lp_head = f"{ctx.out}/lp_{key}/head.pt"
    deps = (f"lp_{key}",) if lp_dep else ()
    need_head = None if lp_dep else (lambda: None if Path(lp_head).exists() else f"LP head {lp_head} missing")
    if ft:
        jobs += with_eval(ctx, ft_job(ctx, key, "ft", seed))
    if lpft:
        j = ft_job(ctx, key, "lpft", seed, deps=deps, ready=need_head)
        jobs += with_eval(ctx, j)
        if wise:
            w = wise_job(ctx, key, j.name, lp_head, deps=(j.name, *deps))
            jobs += with_eval(ctx, w, wise_alpha_dirs(ctx, key, w.name))
    return jobs


def plan_satA(ctx: Ctx) -> list[Job]:
    jobs = []
    for key in SATA_FULL + SATA_FT_ONLY:          # cheap first: features + LP (+ wilds_eval) for every backbone
        jobs += _cheap(ctx, key)
    for key in SATA_FULL:
        jobs += _ft_lpft_wise(ctx, key)
    for key in SATA_FT_ONLY:
        jobs += _ft_lpft_wise(ctx, key, lpft=False)
    return jobs


def clip_keys(ctx: Ctx) -> tuple:
    return CLIP_KEYS + tuple(k for k in ctx.clip_full if k not in CLIP_KEYS)


def plan_satB(ctx: Ctx) -> list[Job]:
    jobs = []
    for key in clip_keys(ctx):                     # cheap first: features, LP, zero-shot head + eval
        jobs += [zs_head_job(ctx, key), *with_eval(ctx, zs_eval_job(ctx, key)), *_cheap(ctx, key)]
    for key in ctx.clip_full:                      # pipeline anchor (CLIP-L ERM vs the leaderboard): ft_zs, ft
        zs = zs_head_path(ctx, key)
        j = ft_job(ctx, key, "ft_zs", deps=(f"zshead_{key}",))
        w = wise_job(ctx, key, j.name, zs, deps=(j.name, f"zshead_{key}"))
        jobs += [*with_eval(ctx, j), *with_eval(ctx, w, wise_alpha_dirs(ctx, key, w.name)),
                 *with_eval(ctx, ft_job(ctx, key, "ft"))]
    for seed in HEADLINE_SEEDS:                    # headline: DINOv3-sat FT + its id_val-selected robust variant
        jobs += _ft_lpft_wise(ctx, HEADLINE_KEY, seed, lp_dep=False, wise=ctx.robust == "wise")
    for key in ctx.clip_full:
        jobs += _ft_lpft_wise(ctx, key, ft=False)
    return jobs


def plan_satC(ctx: Ctx) -> list[Job]:
    return with_eval(ctx, ft_job(ctx, ctx.africa, "ft", loss_weights="region_class"))


PLANS = dict(session0=plan_session0, satA=plan_satA, satB=plan_satB, satC=plan_satC)


def validate(stages, robust=None, africa=None, clip_full=CLIP_FULL_DEFAULT) -> None:
    """Reject bad stage parameters before anything runs."""
    from .models import BACKBONES, backbone_spec

    if "satB" in stages:
        if robust not in ROBUST:
            raise SystemExit(f"satB needs SAT_ROBUST = 'lpft' or 'wise' (DINOv3-sat's id_val-selected robust variant "
                             f"from satA), got {robust!r}")
        for k in clip_full or ():
            if k not in BACKBONES or not backbone_spec(k)["has_text_tower"]:
                raise SystemExit(f"CLIP_FULL: {k!r} is not a registered backbone with a text tower")
            if not (ROOT / "configs" / f"{k}.yaml").exists():
                raise SystemExit(f"CLIP_FULL: no configs/{k}.yaml")
    if "satC" in stages and africa not in SAT_KEYS:
        raise SystemExit(f"satC needs AFRICA_BACKBONE = one of {SAT_KEYS} (the best OOD test backbone from "
                         f"satA/satB, chosen by hand), got {africa!r}")


def plan(stage: str, ctx: Ctx) -> list[Job]:
    if stage not in PLANS:
        raise SystemExit(f"unknown satellite stage {stage!r}; valid: {' | '.join(SAT_STAGES)}")
    validate([stage], ctx.robust, ctx.africa, ctx.clip_full)
    jobs = PLANS[stage](ctx)
    names = [j.name for j in jobs]
    dup = sorted({n for n in names if names.count(n) > 1})
    missing = sorted({d for j in jobs for d in j.deps if d not in names})
    if dup or missing:
        raise RuntimeError(f"bad plan for {stage}: duplicate jobs {dup}, unknown deps {missing}")
    return jobs


def preflight(stage: str, ctx: Ctx) -> None:
    if stage == "satB":
        head = Path(ctx.out) / f"lp_{HEADLINE_KEY}" / "head.pt"
        if not head.exists():
            raise SystemExit(f"satB trains {HEADLINE_KEY} seeds 1-2 from satA's LP head, but {head} is missing: "
                             "launch satB with --resume-from the satA kernel")
    if stage == "satC":
        base = Path(ctx.out) / run_name(ctx.africa, "ft")
        if not _run_done(ctx, base.name):
            print(f"note: no finished plain FT {base.name} in {ctx.out}; the Africa comparison needs it "
                  "(resume from the stage that ran it)", flush=True)


# ------------------------------------------------------------------------------------------------ scheduler
def _now() -> str:
    return time.strftime("%H:%M:%S")


def _log_path(ctx: Ctx, job: Job) -> str | None:
    return f"{ctx.logs}/{re.sub(r'[^A-Za-z0-9_.-]+', '_', job.name)}.log" if ctx.logs and job.gpu else None


def _shell(ctx: Ctx, job: Job, gpu) -> str:
    cmd = f"CUDA_VISIBLE_DEVICES={gpu} {job.cmd}" if gpu is not None else job.cmd
    log = _log_path(ctx, job)
    return f"{cmd} > {log} 2>&1" if log else cmd


def _tail(path, n=TAIL_LINES) -> str:
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError as e:
        return f"(cannot read log: {e})"


def _finished_status(ctx: Ctx, job: Job, rc: int) -> str:
    if rc != 0:
        return f"failed (exit {rc})"
    if ctx.dry_run or job.done is None:
        return "done"
    return "done" if job.done() else "incomplete"


def is_failure(status: str) -> bool:
    return status.startswith("failed") or (status.startswith("blocked") and "failed" in status)


def run_jobs(jobs: list[Job], ctx: Ctx, min_start_minutes: float = MIN_START_MINUTES) -> dict:
    """Run jobs in priority order: a job starts once its deps are done; GPU jobs one per GPU, CPU jobs inline.
    Returns {job name: status}; statuses: done, already done, incomplete (resumable), deferred (deadline),
    blocked (<dep>: <its status>), failed (exit N | not ready: why)."""
    status, info = {}, {}
    pending = list(jobs)
    free = [str(g) for g in ctx.gpus]
    finished = queue.Queue()
    running = {}
    if ctx.logs and not ctx.dry_run:
        Path(ctx.logs).mkdir(parents=True, exist_ok=True)

    def start(job, gpu):
        shell = _shell(ctx, job, gpu)
        print(f"[{_now()}] GPU {gpu} start {job.name}" + (f"  (log {_log_path(ctx, job)})" if _log_path(ctx, job) else "")
              + f"\n  $ {shell}", flush=True)
        info[job.name] = dict(gpu=gpu, t0=time.time())

        def work():
            try:
                rc = subprocess.run(shell, shell=True).returncode
            except Exception as e:   # noqa: BLE001  (report, keep the other GPU going)
                print(f"!!! {job.name}: {type(e).__name__}: {e}", flush=True)
                rc = -1
            finished.put((job, gpu, rc))
        if ctx.dry_run:
            work()
        else:
            running[job.name] = threading.Thread(target=work, daemon=True)
            running[job.name].start()

    def collect(job, gpu, rc):
        running.pop(job.name, None)
        free.append(gpu)
        st = _finished_status(ctx, job, rc)
        status[job.name] = st
        info[job.name]["hours"] = (time.time() - info[job.name]["t0"]) / 3600
        print(f"[{_now()}] GPU {gpu} {job.name}: {st} ({info[job.name]['hours']:.2f} h)", flush=True)
        if st.startswith("failed") and _log_path(ctx, job) and not ctx.dry_run:
            print(f"---- last {TAIL_LINES} lines of {_log_path(ctx, job)}:\n{_tail(_log_path(ctx, job))}", flush=True)

    while pending or running:
        changed = False
        for job in list(pending):
            dep_st = [status.get(d) for d in job.deps]
            if any(s is None for s in dep_st):
                continue
            bad = [d for d in job.deps if status[d] not in DONE]
            if bad and not job.always:
                status[job.name] = f"blocked ({bad[0]}: {status[bad[0]]})"
            elif not ctx.dry_run and job.done is not None and job.done():
                status[job.name] = "already done"
            elif not ctx.dry_run and job.ready is not None and (why := job.ready()):
                status[job.name] = f"failed (not ready: {why})"
            elif not job.gpu:
                print(f"[{_now()}] {job.name}\n  $ {job.cmd}", flush=True)
                info[job.name] = dict(gpu=None, t0=time.time())
                rc = subprocess.run(job.cmd, shell=True).returncode
                status[job.name] = _finished_status(ctx, job, rc)
                info[job.name]["hours"] = (time.time() - info[job.name]["t0"]) / 3600
                if status[job.name] != "done":
                    print(f"!!! {job.name}: {status[job.name]}", flush=True)
            elif free:
                if ctx.deadline is not None and ctx.deadline - time.time() < min_start_minutes * 60:
                    status[job.name] = "deferred"
                    print(f"[{_now()}] {job.name}: deferred ({(ctx.deadline - time.time()) / 60:.1f} min left "
                          f"< {min_start_minutes:g} min)", flush=True)
                else:
                    pending.remove(job)
                    start(job, free.pop(0))
                    changed = True
                    while not finished.empty():   # dry run: finished synchronously
                        collect(*finished.get())
                    continue
            else:
                continue
            pending.remove(job)
            changed = True
            if status[job.name] == "already done":
                print(f"[{_now()}] {job.name}: already done", flush=True)
            elif status[job.name].startswith(("blocked", "failed")):
                print(f"[{_now()}] {job.name}: {status[job.name]}", flush=True)
        if changed:
            continue
        if running:
            collect(*finished.get())
        elif pending:   # nothing can start and nothing runs: unresolvable deps (plan() rejects unknown names)
            for job in pending:
                status[job.name] = "blocked (unresolved deps)"
            pending.clear()
    for name, i in info.items():
        i["status"] = status[name]
    run_jobs.info = info
    return status


# ------------------------------------------------------------------------------------------------ disk handoff
def _size_gb(p: Path) -> float:
    return p.stat().st_size / 1e9 if p.exists() else 0.0


def adopt_checkpoints(ctx: Ctx) -> list[str]:
    """Move satellite-run checkpoints handed off by the previous version (copied into <work>/checkpoints by the
    setup cell's RESUME_FROM copy) to ctx.ckpt, so finetune resumes from last.pt and WiSE finds final.pt."""
    src_root, moved = Path(ctx.work) / "checkpoints", []
    if not src_root.is_dir() or src_root.resolve() == Path(ctx.ckpt).resolve():
        return moved
    for d in sorted(p for p in src_root.iterdir() if p.is_dir() and any(k in p.name for k in SAT_KEYS)):
        for f in sorted(d.iterdir()):
            dst = Path(ctx.ckpt) / d.name / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                f.unlink()
            else:
                shutil.move(str(f), str(dst))
                moved.append(str(dst))
        if not any(d.iterdir()):
            d.rmdir()
    for m in moved:
        print(f"adopted handed-off checkpoint {m} ({_size_gb(Path(m)):.2f} GB)", flush=True)
    return moved


def handoff(jobs: list[Job], status: dict, ctx: Ctx) -> list[str]:
    """Copy what a later session needs to <work>/checkpoints/<run>/: last.pt of unfinished runs, and the theta1
    checkpoint of every WiSE job of this stage that is not done."""
    ck = Path(ctx.ckpt)
    dst_root = Path(ctx.work) / "checkpoints"
    if dst_root.resolve() == ck.resolve():
        return []
    keep = sorted(ck.glob("*/last.pt")) if ck.is_dir() else []
    keep += [Path(j.ckpt_needed) for j in jobs
             if j.ckpt_needed and status.get(j.name) not in DONE and Path(j.ckpt_needed).exists()]
    copied = []
    for p in dict.fromkeys(keep):
        dst = dst_root / p.parent.name / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied.append(str(dst))
        print(f"handoff: {p} -> {dst} ({_size_gb(dst):.2f} GB)", flush=True)
    if not copied:
        print("handoff: no checkpoint is needed by a later session", flush=True)
    return copied


def _disk(ctx: Ctx, when: str) -> None:
    for label, p in (("scratch", ctx.ckpt), ("working", ctx.work)):
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
            u = shutil.disk_usage(p)
            print(f"[disk] {label} {p}: {u.free / 1e9:.0f} GB free of {u.total / 1e9:.0f} GB {when}", flush=True)
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ entry point
def run_stage(stage: str, ctx: Ctx) -> dict:
    jobs = plan(stage, ctx)
    if ctx.dry_run:
        print(f"(dry run: {stage}, {len(jobs)} jobs, every job assumed to succeed)")
    else:
        Path(ctx.ckpt).mkdir(parents=True, exist_ok=True)
        adopt_checkpoints(ctx)
        preflight(stage, ctx)
        _disk(ctx, f"before {stage}")
    status = run_jobs(jobs, ctx)
    if not ctx.dry_run:
        handoff(jobs, status, ctx)
        _disk(ctx, f"after {stage}")
    print(f"\n==== {stage} jobs " + "=" * 60)
    w = max(len(j.name) for j in jobs)
    info = getattr(run_jobs, "info", {})
    for j in jobs:
        h = info.get(j.name, {}).get("hours")
        print(f"  {j.name:<{w}}  {'cpu' if not j.gpu else 'gpu'}  {'-' if h is None else f'{h:5.2f} h'}  "
              f"{status.get(j.name, 'not run')}")
    bad = [j.name for j in jobs if is_failure(status.get(j.name, ""))]
    left = [j.name for j in jobs if status.get(j.name) in ("incomplete", "deferred")
            or status.get(j.name, "").startswith("blocked")]
    if left and not bad:
        print(f"!!! {len(left)} jobs unfinished (deadline): launch the next version with --resume-from this kernel")
    if bad:
        raise SystemExit(f"{stage}: {len(bad)} jobs failed: {', '.join(bad)}")
    return status
