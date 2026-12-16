"""Expand a YAML HP grid into finetune jobs and run them (one at a time, or one per GPU).

  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --list
  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --index 0
  python -m rft.sweep configs/dinov2_vitb14.yaml --method lpft --all --gpus 0,1     # Kaggle T4x2
  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --lr 3e-5 --seeds 0 1 2 --all
Extra finetune flags go after `--` (e.g. `-- --grad_checkpointing --batch_size 16`).
Reruns are safe: finished runs are skipped and unfinished ones resume from last.pt.

Time limit: `--deadline <unix time>` or `--max_hours H` (counted from the sweep's start; also accepted
after `--`) become ONE absolute deadline passed to every job as `finetune --deadline`, so a job that
starts late does not get a fresh budget. A job that would start with under --min_start_minutes left is
not started ("deferred"). Each job runs as a subprocess logging to sweep_<run>.log (sequential mode also
echoes it). The sweep ends with a per-job table (done / stopped-at-deadline / deferred / failed) and
exits nonzero if any job failed, after printing the tail of each failed job's log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .finetune import default_run_name, resolve_feat_norm
from .utils import load_yaml


def expand(config_path, method, seeds=(0,), lrs=None, train_subset=None, out_dir="outputs", loss_weights=None,
           feat_norm=None):
    """loss_weights / feat_norm: the finetune --loss_weights / --[no-]feat_norm passed after `--` (override the
    config's), so the run name matches the one finetune would derive (_rwrc for region_class; _nfn for a random-head
    FT whose effective feat_norm is off while the config's is on, see finetune.resolve_feat_norm)."""
    cfg = load_yaml(config_path)
    grid = cfg["grids"][method]
    lrs = lrs or grid["lr"]
    subset_tag = f"_n{train_subset}" if train_subset else ""
    jobs = []
    for lr in lrs:
        for seed in seeds:
            run_cfg = dict(method=method, backbone=cfg["backbone"], lr=float(lr), seed=int(seed),
                           train_subset=train_subset, lora_rank=cfg.get("lora_rank"),
                           loss_weights=loss_weights or cfg.get("loss_weights"),
                           feat_norm=resolve_feat_norm(method, cfg, feat_norm),
                           config_feat_norm=bool(cfg.get("feat_norm", False)))
            run = default_run_name(run_cfg)
            argv = ["--config", str(config_path), "--method", method, "--lr", f"{float(lr):g}",
                    "--seed", str(seed), "--run", run]
            if train_subset:
                argv += ["--train_subset", str(train_subset)]
            if method in ("lpft", "ft_zs"):
                key, default = (("lp_head", "{out_dir}/lp_{backbone}{subset_tag}/head.pt") if method == "lpft"
                                else ("zs_head", "{out_dir}/zeroshot_{backbone}/head.pt"))
                tmpl = cfg.get(key, default)
                argv += ["--init_head", tmpl.format(out_dir=out_dir, backbone=cfg["backbone"], subset_tag=subset_tag)]
            jobs.append(dict(run=run, argv=argv))
    return jobs


FINETUNE_CMD = [sys.executable, "-m", "rft.finetune"]
POLL_SECONDS = 5
TAIL_LINES = 40
OK_STATUSES = ("done", "stopped-at-deadline", "stopped", "deferred")


def _pop_flag(extra: list, flag: str):
    """Remove every `flag value` pair from extra (in place); return the last value or None."""
    val = None
    while flag in extra:
        i = extra.index(flag)
        val = extra[i + 1]
        del extra[i:i + 2]
    return val


def job_status(returncode: int, run_json: Path) -> str:
    if returncode != 0:
        return f"failed (exit {returncode})"
    if not run_json.exists():
        return "failed (exit 0 but no run.json)"
    info = json.loads(run_json.read_text())
    if info.get("status") == "done":
        return "done"
    if info.get("stop_reason") in ("deadline", "max_hours"):
        return "stopped-at-deadline"
    return "stopped"   # e.g. --stop_after_epochs; resumable, not a failure


def _too_late(deadline, min_start_s) -> bool:
    return deadline is not None and deadline - time.time() < min_start_s


def _fmt_time(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def _tail(path, n=TAIL_LINES) -> str:
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError as e:
        return f"(cannot read log: {e})"
    return "\n".join(lines[-n:])


def _summary(results, deadline):
    print("\n==== sweep summary " + "=" * 60
          + (f"\n  deadline {_fmt_time(deadline)} ({(deadline - time.time()) / 3600:+.2f} h from now)" if deadline else ""))
    w = max([len(r["run"]) for r in results] + [3])
    print(f"  {'run':<{w}}  {'status':<20}  log")
    for r in results:
        print(f"  {r['run']:<{w}}  {r['status']:<20}  {r['log'] or '-'}")
    failed = [r for r in results if r["status"] not in OK_STATUSES]
    for r in failed:
        print(f"\n---- {r['run']} failed; last {TAIL_LINES} lines of {r['log']}:\n{_tail(r['log'])}")
    print(flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(results)} sweep jobs failed: {', '.join(r['run'] for r in failed)}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--method", required=True, choices=["ft", "lpft", "ft_zs"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--lr", type=float, nargs="+", help="restrict the grid (e.g. the selected lr for extra seeds)")
    ap.add_argument("--train_subset", type=int)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--index", type=int, nargs="+")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--gpus", help="comma list; run jobs in parallel, one per GPU")
    ap.add_argument("--deadline", type=float, help="absolute unix time shared by every job (finetune --deadline)")
    ap.add_argument("--max_hours", type=float, help="hours from the sweep's start, turned into one shared deadline")
    ap.add_argument("--min_start_minutes", type=float, default=10,
                    help="do not start a job with less than this left before the deadline (reported as deferred)")
    a = ap.parse_args(argv)
    t_start = time.time()
    deadlines = [float(v) for v in (a.deadline, _pop_flag(extra, "--deadline")) if v is not None]
    deadlines += [t_start + float(v) * 3600 for v in (a.max_hours, _pop_flag(extra, "--max_hours")) if v is not None]
    deadline = min(deadlines) if deadlines else None
    out_dir = extra[extra.index("--out_dir") + 1] if "--out_dir" in extra else "outputs"
    loss_weights = extra[extra.index("--loss_weights") + 1] if "--loss_weights" in extra else None
    fn = [f for f in extra if f in ("--feat_norm", "--no-feat_norm")]
    feat_norm = (fn[-1] == "--feat_norm") if fn else None   # argparse: the last one wins
    jobs = expand(a.config, a.method, a.seeds, a.lr, a.train_subset, out_dir=out_dir, loss_weights=loss_weights,
                  feat_norm=feat_norm)
    if a.list:
        for i, j in enumerate(jobs):
            print(i, "python -m rft.finetune " + " ".join(j["argv"] + extra))
        return jobs
    picked = [jobs[i] for i in a.index] if a.index else jobs
    tail = ["--deadline", f"{deadline:.0f}"] if deadline is not None else []
    min_start_s = a.min_start_minutes * 60
    if deadline is not None:
        print(f"=== deadline {_fmt_time(deadline)} for all {len(picked)} jobs "
              f"({(deadline - t_start) / 3600:.2f} h from now)", flush=True)
    results = {j["run"]: dict(run=j["run"], argv=j["argv"], status="not run", log=None) for j in picked}

    def cmd(j):
        return [*FINETUNE_CMD, *j["argv"], *extra, *tail]

    def log_path(j):
        return str(Path(f"sweep_{j['run']}.log").resolve())

    def finish(j, returncode):
        results[j["run"]]["status"] = job_status(returncode, Path(out_dir) / j["run"] / "run.json")

    def defer(j):
        results[j["run"]]["status"] = "deferred"
        print(f"=== {j['run']}: deferred ({(deadline - time.time()) / 60:.1f} min left "
              f"< {a.min_start_minutes:g} min)", flush=True)

    env0 = dict(os.environ, PYTHONUNBUFFERED="1")
    if not a.gpus:
        for j in picked:
            if _too_late(deadline, min_start_s):
                defer(j)
                continue
            results[j["run"]]["log"] = log_path(j)
            print(f"=== {j['run']} (log: {log_path(j)})", flush=True)
            with open(log_path(j), "a") as log:
                p = subprocess.Popen(cmd(j), env=env0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace", bufsize=1)
                for line in p.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                p.wait()
            finish(j, p.returncode)
            print(f"=== {j['run']}: {results[j['run']]['status']}", flush=True)
    else:
        gpus = a.gpus.split(",")
        queue, running = list(picked), {}
        while queue or running:
            for gpu in gpus:
                if gpu not in running and queue:
                    j = queue.pop(0)
                    if _too_late(deadline, min_start_s):
                        defer(j)
                        continue
                    results[j["run"]]["log"] = log_path(j)
                    log = open(log_path(j), "a")
                    print(f"=== GPU {gpu}: {j['run']} (log: {log_path(j)})", flush=True)
                    running[gpu] = (subprocess.Popen(cmd(j), env=dict(env0, CUDA_VISIBLE_DEVICES=gpu),
                                                     stdout=log, stderr=subprocess.STDOUT), j, log)
            for gpu, (p, j, log) in list(running.items()):
                if p.poll() is not None:
                    log.close()
                    finish(j, p.returncode)
                    print(f"=== GPU {gpu}: {j['run']} exited {p.returncode}: {results[j['run']]['status']}", flush=True)
                    del running[gpu]
            if queue or running:
                time.sleep(POLL_SECONDS)
    out = list(results.values())
    _summary(out, deadline)
    return out


if __name__ == "__main__":
    main()
