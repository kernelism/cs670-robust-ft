"""Kaggle stages of the satellite round: session0, satA, satB, satC, satP (docs/superpowers/plans/2026-12-15-...).

The notebook's stage cell (scripts/make_notebooks.py) calls `run_stage(stage, ctx)`. A stage is a list of jobs in
priority order with dependencies; `run_jobs` keeps one GPU job per GPU (T4 x2) and runs the CPU jobs (wilds_eval,
merges) in between. After every start the scan restarts from the highest-priority job. GPU jobs run as
`subprocess.Popen(<shell string>, shell=True, start_new_session=True)` (one process group each, so the deadline
watchdog can kill the whole group); CPU jobs and dry runs go through `subprocess.run(<shell string>, shell=True)`, so
a dry run (`scripts/kaggle_api.py launch --dry-run`, tests) records every command without running anything.

  session0  smoke_backbones on CUDA for the six backbones (one process per GPU): micro 32 then 16 (+ grad
            checkpointing on OOM), AMP, img/s train + eval, peak memory, kNN-1 + zero-shot sanity, weight sha256
            -> outputs/session0.json.
  satA      DINOv3-sat, DINOv3-web, Satlas: features -> LP -> FT, LP-FT -> WiSE (LP head + LP-FT final.pt).
  satB      in priority order: (a) fixed FT (..._nfn, below) seed 0 of DINOv3-web and DINOv3-sat; (b) CLIP-L
            zero-shot head -> zero-shot eval, features -> LP, ft_zs (the leaderboard ERM anchor); (c) satA's other
            jobs (carry-over: DINOv3-web WiSE, Satlas LP-FT/WiSE); (d) Satlas fixed FT; (e) SkyCLIP, RemoteCLIP
            zero-shot + features -> LP; (f) CLIP-L FT (random head), LP-FT, WiSE (LP start), wise_zs (zero-shot
            start), then the same family for every extra CLIP_FULL key; (g) last: DINOv3-sat seeds 1-2 FT, then
            their robust variant SAT_ROBUST (lpft | wise).
  satC      Africa fix: FT with --loss_weights region_class (run name ..._nfn_rwrc) on AFRICA_BACKBONE; then the
            Satlas LP at 512 px input (its pretraining size; a local ablation gained ~5.5 id_val points over 256):
            features_satlas_swinv2b_r512 -> lp_satlas_swinv2b_r512 (+ wilds_eval); then satB's jobs (carry-over, so
            both GPUs stay busy; needs SAT_ROBUST too). Time: Satlas features at 256 took ~0.32 h for all splits on
            one T4; at 512 (~4x the pixels) expect ~1.3 h, at eval batch HIRES_EVAL_BS.
Random-head FT (--method ft) runs without feature normalisation (configs: ft_feat_norm: false; LP, LP-FT, WiSE and
ft_zs keep feat_norm): with it, at lr 3e-5 the loss stayed near ln 62 (satA's DINOv3 FT: 4.13 -> ~3.3 at epoch 3 of
5). Those runs are named ..._nfn (finetune.default_run_name), so the broken satA runs (same name without _nfn) are
never adopted as done; adopt_checkpoints drops their handed-off checkpoints (broken_ft_runs).
  satP      Prithvi (run by a teammate on his own Kaggle account): features -> LP -> FT, LP-FT -> WiSE.
Carry-over jobs come last and are skipped as "already done" when their results exist (run.json / preds).
Every finished run (LP, zero-shot, FT, each WiSE alpha) gets `python -m rft.wilds_eval`.

Matched-recipe configs keep the last epoch (keep: last), so a run's evaluated weights are final.pt (there is no
best.pt); the WiSE theta1 path follows the config's keep rule and is checked against the run's run.json eval_ckpt.
Micro-batch and grad checkpointing come from configs/<key>.yaml (batch_size, grad_checkpointing): the one place to
change after Session 0.

Time: every finetune job gets the stage's absolute --deadline through rft.sweep (stops cleanly before an epoch that
would end after it; resumable from last.pt); WiSE gets it too (stops before an alpha that would overrun); no GPU job
starts with under MIN_START_MINUTES left, and a finetune without a last.pt to resume from not with under
FRESH_START_MINUTES left ("deferred"). A watchdog kills every GPU job still running KILL_GRACE_MINUTES after the
deadline (os.killpg on its process group) so the handoff always runs before Kaggle's 12 h stop.

Failures: a failed job is reported (log tail, outputs/<stage>_status.json) and the stage still ends normally, so the
kernel ends COMPLETE and the next version can --resume-from it; only setup/preflight errors raise.

Disk: checkpoints, features and weight caches live on SCRATCH (not saved by Kaggle). Finished runs are recognised
from outputs/<run>/run.json, never from a checkpoint, so nothing needs a finished run's weights except a WiSE that
has not run yet. At the end of a stage the checkpoints a later session needs are copied to
/kaggle/working/checkpoints/<run>/: last.pt of unfinished runs (to resume) and final.pt of finished runs whose WiSE is
not done. The next version (RESUME_FROM) copies them into /kaggle/working and `adopt_checkpoints` moves them back to
SCRATCH.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
SAT_STAGES = ("session0", "satA", "satB", "satC", "satP")
SAT_KEYS = ("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b", "prithvi_eo2_300m", "clip_vitl14",
            "skyclip_vitl14", "remoteclip_vitl14")
SATA_FULL = ("dinov3_vitl16_sat", "dinov3_vitl16_web", "satlas_swinv2b")   # LP, FT, LP-FT, WiSE
SATP_KEY = "prithvi_eo2_300m"                                              # satP: LP, FT, LP-FT, WiSE
CLIP_KEYS = ("clip_vitl14", "skyclip_vitl14", "remoteclip_vitl14")         # satB: LP + zero-shot for each
CLIP_ANCHOR = "clip_vitl14"            # always gets the full FT family (the ERM anchor vs the leaderboard)
CLIP_FULL_DEFAULT = (CLIP_ANCHOR,)     # SkyCLIP's image tower is ~0.05% from CLIP-L's: no FT family by default
HEADLINE_KEY, HEADLINE_SEEDS = "dinov3_vitl16_sat", (1, 2)
FIXED_FT_FIRST = ("dinov3_vitl16_web", "dinov3_vitl16_sat")   # satB's first jobs: their ..._nfn FT, seed 0
ROBUST = ("lpft", "wise")
SESSION0_SPLIT = (("dinov3_vitl16_web", "dinov3_vitl16_sat", "satlas_swinv2b"),
                  ("prithvi_eo2_300m", "clip_vitl14", "skyclip_vitl14"))
SESSION0_MICRO = (32, 16)
SESSION0_STEPS = 20
EVAL_SPLITS = ("id_val", "id_test", "val", "test")
SPLITS = ("train",) + EVAL_SPLITS
MIN_START_MINUTES = 10      # no GPU job starts with less left before the deadline
FRESH_START_MINUTES = 60    # ... and no finetune without a last.pt to resume from with less than this left
KILL_GRACE_MINUTES = 15     # watchdog: GPU jobs still running this long after the deadline are killed
KILL_TERM_WAIT_S = 60       # SIGTERM -> wait -> SIGKILL
WATCH_POLL_S = 30
DONE = ("done", "already done")
TAIL_LINES = 40
HIRES = (("satlas_swinv2b", 512),)   # satC: (backbone, input size) LPs at a non-default input size
HIRES_EVAL_BS = 32   # feature batch for those (Swin-v2-B @512, fp16 autocast, no grad: well inside a 16 GB T4)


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
    clip_full: tuple = CLIP_FULL_DEFAULT   # CLIP keys with the full FT family, besides CLIP_ANCHOR (always)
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
    resume_ckpt: str | None = None             # finetune: last.pt it resumes from (absent -> fresh start)


# ------------------------------------------------------------------------------------------------ config helpers
def load_cfg(key: str) -> dict:
    from .utils import load_yaml

    p = ROOT / "configs" / f"{key}.yaml"
    if not p.exists():
        raise SystemExit(f"no config {p} for {key!r}")
    return load_yaml(p)


def run_name(key: str, method: str, seed: int = 0, loss_weights: str | None = None, feat_norm: bool | None = None) -> str:
    """The run name rft.sweep / rft.finetune give this job (full train, the config's single lr). feat_norm: an explicit
    override (None = the config's effective value; a random-head FT on a new backbone -> ..._nfn)."""
    from .finetune import default_run_name, resolve_feat_norm

    cfg = load_cfg(key)
    return default_run_name(dict(method=method, backbone=key, lr=float(cfg["grids"][method]["lr"][0]), seed=int(seed),
                                 train_subset=None, lora_rank=cfg.get("lora_rank"),
                                 loss_weights=loss_weights or cfg.get("loss_weights"),
                                 feat_norm=resolve_feat_norm(method, cfg, feat_norm),
                                 config_feat_norm=bool(cfg.get("feat_norm", False))))


def broken_ft_runs(seeds=(0, 1, 2)) -> set[str]:
    """Random-head FT runs of the satellite backbones trained WITH feat_norm (satA, before ft_feat_norm): the loss
    stayed near ln 62, so they are never scheduled, resumed or handed off (their fixed runs are named ..._nfn)."""
    return {run_name(k, "ft", s, lw, feat_norm=True) for k in SAT_KEYS for s in seeds for lw in (None, "region_class")
            if run_name(k, "ft", s, lw) != run_name(k, "ft", s, lw, feat_norm=True)}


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


def _sized(key: str, input_size: int | None) -> tuple[str, str]:
    """(name, extra args) of an input-size override: (key, '') or (key_r<N>, ' --input_size N')."""
    return (key, "") if input_size is None else (f"{key}_r{int(input_size)}", f" --input_size {int(input_size)}")


def features_job(ctx: Ctx, key: str, deps=(), always: bool = False, input_size: int | None = None,
                 batch_size: int | None = None) -> Job:
    name, sz = _sized(key, input_size)
    fdir = Path(ctx.feat) / name
    bs = f" --batch_size {int(batch_size)}" if batch_size else ""

    def done():   # cached features, or the LP they feed is already finished (features are not saved on Kaggle)
        lp = Path(ctx.out) / f"lp_{name}"
        return (all((fdir / f"{s}{x}.npy").exists() for s in SPLITS for x in ("", "_idx", "_y"))
                or ((lp / "head.pt").exists() and (lp / "run.json").exists()))
    return Job(f"features_{name}", f"python -m rft.features --backbone {key} --data_dir {ctx.data} --out {fdir} "
               f"--weights_log {ctx.out}/weights/{name}.json{sz}{bs}", done=done, deps=tuple(deps), always=always)


def lp_job(ctx: Ctx, key: str, input_size: int | None = None) -> Job:
    name, sz = _sized(key, input_size)
    d = Path(ctx.out) / f"lp_{name}"
    return Job(f"lp_{name}", f"python -m rft.linear_probe --config configs/{key}.yaml --backbone {key} "
               f"--features_dir {ctx.feat}/{name} --data_dir {ctx.data} --out_dir {ctx.out}{sz}",
               deps=(f"features_{name}",), done=lambda: (d / "head.pt").exists() and (d / "run.json").exists())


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
    return Job(run, cmd, deps=tuple(deps), done=lambda: _run_done(ctx, run), ready=ready,
               resume_ckpt=f"{ctx.ckpt}/{run}/last.pt")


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


def _clip_cheap(ctx: Ctx, key: str) -> list[Job]:
    """Zero-shot head + eval, features + LP. features waits for the zero-shot head (same weight download: no two
    processes fetch/extract one checkpoint at once) but runs whatever the head's status (always=True)."""
    lp = lp_job(ctx, key)
    return [zs_head_job(ctx, key), *with_eval(ctx, zs_eval_job(ctx, key)),
            features_job(ctx, key, deps=(f"zshead_{key}",), always=True), *with_eval(ctx, lp)]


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


def _ft_zs(ctx: Ctx, key: str) -> list[Job]:
    """FT from the zero-shot head (the original WiSE-FT setting; the leaderboard ERM anchor)."""
    return with_eval(ctx, ft_job(ctx, key, "ft_zs", deps=(f"zshead_{key}",)))


def _clip_lpft_wise(ctx: Ctx, key: str) -> list[Job]:
    """FT from a random head (..._nfn), LP-FT + WiSE (LP head start) and wise_zs (zero-shot head start, theta1 =
    ft_zs)."""
    ft_zs = run_name(key, "ft_zs")
    w = wise_job(ctx, key, ft_zs, zs_head_path(ctx, key), deps=(ft_zs, f"zshead_{key}"))
    return [*_ft_lpft_wise(ctx, key), *with_eval(ctx, w, wise_alpha_dirs(ctx, key, w.name))]


def _carry_over(jobs: list[Job], later: list[Job]) -> list[Job]:
    """jobs, then the jobs of `later` not already in it (by name) at the lowest priority."""
    names = {j.name for j in jobs}
    return jobs + [j for j in later if j.name not in names]


def plan_satA(ctx: Ctx) -> list[Job]:
    jobs = []
    for key in SATA_FULL:                         # cheap first: features + LP (+ wilds_eval) for every backbone
        jobs += _cheap(ctx, key)
    for key in SATA_FULL:
        jobs += _ft_lpft_wise(ctx, key)
    return jobs


def plan_satP(ctx: Ctx) -> list[Job]:
    return _cheap(ctx, SATP_KEY) + _ft_lpft_wise(ctx, SATP_KEY)


def clip_full_keys(ctx: Ctx) -> tuple:
    """CLIP keys with the full FT family: CLIP_ANCHOR always, plus ctx.clip_full (--clip-full adds keys)."""
    return (CLIP_ANCHOR,) + tuple(dict.fromkeys(k for k in ctx.clip_full or () if k != CLIP_ANCHOR))


def clip_keys(ctx: Ctx) -> tuple:
    return CLIP_KEYS + tuple(k for k in clip_full_keys(ctx) if k not in CLIP_KEYS)


def plan_satB(ctx: Ctx) -> list[Job]:
    """Priority order (satA's FT runs were trained with feat_norm: their fixed ..._nfn runs come first)."""
    sat_a = plan_satA(ctx)
    a_ft = {run_name(k, "ft") for k in SATA_FULL}
    a_ft |= {f"wilds_eval_{n}" for n in a_ft}
    jobs = []
    for key in FIXED_FT_FIRST:                     # a. fixed FT seed 0 of both DINOv3s
        jobs += with_eval(ctx, ft_job(ctx, key, "ft"))
    jobs += _clip_cheap(ctx, CLIP_ANCHOR) + _ft_zs(ctx, CLIP_ANCHOR)   # b. CLIP-L cheap + ft_zs (ERM anchor)
    jobs += [j for j in sat_a if j.name not in a_ft]   # c. satA carry-over (DINOv3-web WiSE, Satlas LP-FT/WiSE)
    jobs += with_eval(ctx, ft_job(ctx, "satlas_swinv2b", "ft"))       # d. Satlas fixed FT
    for key in clip_keys(ctx):                     # e. SkyCLIP, RemoteCLIP (+ extra keys): zero-shot, features, LP
        if key != CLIP_ANCHOR:
            jobs += _clip_cheap(ctx, key)
    jobs += _clip_lpft_wise(ctx, CLIP_ANCHOR)      # f. CLIP-L random-head FT, LP-FT, WiSE, wise_zs
    for key in clip_full_keys(ctx)[1:]:            # --clip-full extras
        jobs += _ft_zs(ctx, key) + _clip_lpft_wise(ctx, key)
    for seed in HEADLINE_SEEDS:                    # g. last: DINOv3-sat FT seeds 1-2 ...
        jobs += _ft_lpft_wise(ctx, HEADLINE_KEY, seed, lp_dep=False, lpft=False)
    for seed in HEADLINE_SEEDS:                    # ... then its id_val-selected robust variant
        jobs += _ft_lpft_wise(ctx, HEADLINE_KEY, seed, lp_dep=False, ft=False, wise=ctx.robust == "wise")
    return _carry_over(jobs, sat_a)


def _hires_lp(ctx: Ctx, key: str, input_size: int) -> list[Job]:
    """features -> LP (+ wilds_eval) at a non-default input size: runs features_<key>_r<N>, lp_<key>_r<N>."""
    return [features_job(ctx, key, input_size=input_size, batch_size=HIRES_EVAL_BS),
            *with_eval(ctx, lp_job(ctx, key, input_size=input_size))]


def plan_satC(ctx: Ctx) -> list[Job]:
    jobs = with_eval(ctx, ft_job(ctx, ctx.africa, "ft", loss_weights="region_class"))
    for key, size in HIRES:
        jobs += _hires_lp(ctx, key, size)
    return _carry_over(jobs, plan_satB(ctx))


PLANS = dict(session0=plan_session0, satA=plan_satA, satB=plan_satB, satC=plan_satC, satP=plan_satP)


def validate(stages, robust=None, africa=None, clip_full=CLIP_FULL_DEFAULT) -> None:
    """Reject bad stage parameters before anything runs."""
    from .models import BACKBONES, backbone_spec

    if "satC" in stages and africa not in SAT_KEYS:
        raise SystemExit(f"satC needs AFRICA_BACKBONE = one of {SAT_KEYS} (the best OOD test backbone from "
                         f"satA/satB, chosen by hand), got {africa!r}")
    if "satB" in stages or "satC" in stages:   # satC carries satB's jobs over
        if robust not in ROBUST:
            raise SystemExit(f"satB/satC need SAT_ROBUST = 'lpft' or 'wise' (DINOv3-sat's id_val-selected robust "
                             f"variant from satA), got {robust!r}")
        for k in clip_full or ():
            if k not in BACKBONES or not backbone_spec(k)["has_text_tower"]:
                raise SystemExit(f"CLIP_FULL: {k!r} is not a registered backbone with a text tower")
            if not (ROOT / "configs" / f"{k}.yaml").exists():
                raise SystemExit(f"CLIP_FULL: no configs/{k}.yaml")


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


def is_unfinished(status: str | None) -> bool:
    """Resumable by a later version: stopped at the deadline, deferred, killed by the watchdog or blocked by one."""
    return status is not None and not is_failure(status) and status not in DONE


def _kill_group(pid: int, sig) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_jobs(jobs: list[Job], ctx: Ctx, min_start_minutes: float = MIN_START_MINUTES,
             fresh_start_minutes: float = FRESH_START_MINUTES, kill_grace_minutes: float = KILL_GRACE_MINUTES,
             poll_s: float | None = None, status: dict | None = None) -> dict:
    """Run jobs in priority order: a job starts once its deps are done; GPU jobs one per GPU, CPU jobs inline.
    After each start the scan restarts from the top, so a high-priority job whose deps just finished is never
    passed over for a lower one. Returns {job name: status} (filled into `status` if given); statuses: done,
    already done, incomplete (resumable), deferred (deadline), killed (watchdog, resumable), blocked (<dep>: <its
    status>), failed (exit N | not ready: why)."""
    status = {} if status is None else status
    info = {}
    run_jobs.info = info
    poll_s = WATCH_POLL_S if poll_s is None else poll_s
    pending = list(jobs)
    free = [str(g) for g in ctx.gpus]
    finished = queue.Queue()
    running, procs, killed = {}, {}, set()
    kill_at = ctx.deadline + kill_grace_minutes * 60 if ctx.deadline is not None else None
    if ctx.logs and not ctx.dry_run:
        Path(ctx.logs).mkdir(parents=True, exist_ok=True)

    def start(job, gpu):
        shell = _shell(ctx, job, gpu)
        print(f"[{_now()}] GPU {gpu} start {job.name}" + (f"  (log {_log_path(ctx, job)})" if _log_path(ctx, job) else "")
              + f"\n  $ {shell}", flush=True)
        info[job.name] = dict(gpu=gpu, t0=time.time())

        def work():
            try:
                if ctx.dry_run:
                    rc = subprocess.run(shell, shell=True).returncode
                else:   # own session = own process group: the watchdog kills the shell and all its children
                    p = subprocess.Popen(shell, shell=True, start_new_session=True)
                    procs[job.name] = p
                    rc = p.wait()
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
        if job.name in status:   # already given up on (watchdog): a late exit must not free its GPU twice
            return
        running.pop(job.name, None)
        procs.pop(job.name, None)
        free.append(gpu)
        st = _finished_status(ctx, job, rc)
        if job.name in killed and st not in DONE:
            st = f"killed ({kill_grace_minutes:g} min after the deadline; resumable)"
        status[job.name] = st
        info[job.name]["hours"] = (time.time() - info[job.name]["t0"]) / 3600
        print(f"[{_now()}] GPU {gpu} {job.name}: {st} ({info[job.name]['hours']:.2f} h)", flush=True)
        if st.startswith("failed") and _log_path(ctx, job) and not ctx.dry_run:
            print(f"---- last {TAIL_LINES} lines of {_log_path(ctx, job)}:\n{_tail(_log_path(ctx, job))}", flush=True)

    def watchdog():
        """Past deadline + grace: SIGTERM every running job's process group, then SIGKILL what is left."""
        if kill_at is None or time.time() < kill_at or not running:
            return
        victims = [n for n in running if n not in killed and n in procs]   # in procs: its Popen exists
        if not victims:
            return
        print(f"[{_now()}] !!! watchdog: {kill_grace_minutes:g} min past the deadline, killing {', '.join(victims)}",
              flush=True)
        ps = {n: procs[n] for n in victims}
        for n, p in ps.items():
            killed.add(n)
            _kill_group(p.pid, signal.SIGTERM)
        t_end = time.time() + KILL_TERM_WAIT_S
        while time.time() < t_end and any(p.poll() is None for p in ps.values()):
            time.sleep(0.2)
        for p in ps.values():   # the shell may be gone while its children are not: always SIGKILL the group
            _kill_group(p.pid, signal.SIGKILL)

    def wait_one():
        while True:
            watchdog()
            try:
                collect(*finished.get(timeout=poll_s))
                return
            except queue.Empty:
                if killed and all(n in killed for n in running) and time.time() > kill_at + KILL_TERM_WAIT_S + 60:
                    for n in list(running):   # SIGKILL sent and still no exit: give up on the thread
                        print(f"!!! {n}: no exit after SIGKILL; leaving it", flush=True)
                        j = next(j for j in jobs if j.name == n)
                        collect(j, info[n]["gpu"], -9)
                    return

    def too_late(job) -> str | None:
        if ctx.deadline is None:
            return None
        left = ctx.deadline - time.time()
        need = min_start_minutes
        if job.resume_ckpt is not None and not Path(job.resume_ckpt).exists():
            need = max(need, fresh_start_minutes)   # a fresh finetune: under an hour it cannot finish an epoch+eval
        if left < need * 60:
            return f"{left / 60:.1f} min left < {need:g} min" + (" (fresh start)" if need > min_start_minutes else "")
        return None

    try:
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
                    why_late = too_late(job)
                    if why_late:
                        status[job.name] = "deferred"
                        print(f"[{_now()}] {job.name}: deferred ({why_late})", flush=True)
                    else:
                        pending.remove(job)
                        start(job, free.pop(0))
                        changed = True
                        while not finished.empty():   # dry run: finished synchronously
                            collect(*finished.get())
                        break   # rescan from the highest-priority job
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
                wait_one()
            elif pending:   # nothing can start and nothing runs: unresolvable deps (plan() rejects unknown names)
                for job in pending:
                    status[job.name] = "blocked (unresolved deps)"
                pending.clear()
    except BaseException:   # scheduler error / interrupt: the jobs run in their own sessions, so kill them
        for p in list(procs.values()):
            _kill_group(p.pid, signal.SIGKILL)
        raise
    for name, i in info.items():
        i["status"] = status[name]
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
    broken = broken_ft_runs()
    for d in sorted(p for p in src_root.iterdir() if p.is_dir() and p.name in broken):
        shutil.rmtree(d)   # never resumed (the fixed run is ..._nfn) and never handed off again
        print(f"dropped handed-off checkpoint {d.name}: random-head FT trained with feat_norm (fixed run: "
              f"{d.name.replace('_rwrc', '')}_nfn{'_rwrc' if d.name.endswith('_rwrc') else ''})", flush=True)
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
def write_status(stage: str, jobs: list[Job], status: dict, ctx: Ctx, t0: float) -> dict:
    info = getattr(run_jobs, "info", {})
    rep = dict(stage=stage, started=t0, ended=time.time(), deadline=ctx.deadline,
               jobs={j.name: dict(status=status.get(j.name, "not run"), gpu=info.get(j.name, {}).get("gpu"),
                                  hours=info.get(j.name, {}).get("hours")) for j in jobs},
               failed=[j.name for j in jobs if is_failure(status.get(j.name, ""))],
               unfinished=[j.name for j in jobs if is_unfinished(status.get(j.name))])
    p = Path(ctx.out) / f"{stage}_status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1) + "\n")
    tmp.replace(p)
    return rep


def run_stage(stage: str, ctx: Ctx) -> dict:
    """Plan, preflight, adopt handed-off checkpoints, run; the handoff and outputs/<stage>_status.json are written
    whatever happens. Job failures are reported, not raised (the kernel must end COMPLETE for --resume-from);
    setup / preflight errors raise."""
    jobs = plan(stage, ctx)
    run_jobs.info = {}
    status, t0 = {}, time.time()
    if ctx.dry_run:
        print(f"(dry run: {stage}, {len(jobs)} jobs, every job assumed to succeed)")
        run_jobs(jobs, ctx, status=status)
    else:
        preflight(stage, ctx)
        Path(ctx.ckpt).mkdir(parents=True, exist_ok=True)
        adopt_checkpoints(ctx)
        _disk(ctx, f"before {stage}")
        try:
            run_jobs(jobs, ctx, status=status)
        finally:
            try:
                handoff(jobs, status, ctx)
            finally:
                write_status(stage, jobs, status, ctx, t0)
                _disk(ctx, f"after {stage}")
    print(f"\n==== {stage} jobs " + "=" * 60)
    w = max(len(j.name) for j in jobs)
    info = getattr(run_jobs, "info", {})
    for j in jobs:
        h = info.get(j.name, {}).get("hours")
        print(f"  {j.name:<{w}}  {'cpu' if not j.gpu else 'gpu'}  {'-' if h is None else f'{h:5.2f} h'}  "
              f"{status.get(j.name, 'not run')}")
    bad = [j.name for j in jobs if is_failure(status.get(j.name, ""))]
    left = [j.name for j in jobs if is_unfinished(status.get(j.name))]
    if left:
        print(f"!!! {len(left)} jobs unfinished (deadline): launch the next version with --resume-from this kernel")
    if bad:
        print(f"!!! {stage}: {len(bad)} jobs failed: {', '.join(bad)} (see the log tails above and "
              f"outputs/{stage}_status.json); the stage still ends normally so --resume-from works", flush=True)
    return status
