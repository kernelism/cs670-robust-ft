"""Expand a YAML HP grid into finetune jobs and run them (one at a time, or one per GPU).

  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --list
  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --index 0
  python -m rft.sweep configs/dinov2_vitb14.yaml --method lpft --all --gpus 0,1     # Kaggle T4x2
  python -m rft.sweep configs/dinov2_vitb14.yaml --method ft --lr 3e-5 --seeds 0 1 2 --all
Extra finetune flags go after `--` (e.g. `-- --max_hours 11 --grad_checkpointing`).
Reruns are safe: finished runs are skipped and unfinished ones resume from last.pt.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .finetune import default_run_name
from .utils import load_yaml


def expand(config_path, method, seeds=(0,), lrs=None, train_subset=None, out_dir="outputs"):
    cfg = load_yaml(config_path)
    grid = cfg["grids"][method]
    lrs = lrs or grid["lr"]
    subset_tag = f"_n{train_subset}" if train_subset else ""
    jobs = []
    for lr in lrs:
        for seed in seeds:
            run_cfg = dict(method=method, backbone=cfg["backbone"], lr=float(lr), seed=int(seed),
                           train_subset=train_subset, lora_rank=cfg.get("lora_rank"))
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
    a = ap.parse_args(argv)
    out_dir = extra[extra.index("--out_dir") + 1] if "--out_dir" in extra else "outputs"
    jobs = expand(a.config, a.method, a.seeds, a.lr, a.train_subset, out_dir=out_dir)
    if a.list:
        for i, j in enumerate(jobs):
            print(i, "python -m rft.finetune " + " ".join(j["argv"] + extra))
        return jobs
    picked = [jobs[i] for i in a.index] if a.index else jobs
    if not a.gpus:
        from .finetune import main as finetune_main
        for j in picked:
            print(f"=== {j['run']}", flush=True)
            finetune_main(j["argv"] + extra)
        return picked
    gpus = a.gpus.split(",")
    queue, running = list(picked), {}
    while queue or running:
        for gpu in gpus:
            if gpu not in running and queue:
                j = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                log = open(f"sweep_{j['run']}.log", "a")
                print(f"=== GPU {gpu}: {j['run']} (log: sweep_{j['run']}.log)", flush=True)
                running[gpu] = (subprocess.Popen([sys.executable, "-m", "rft.finetune", *j["argv"], *extra],
                                                 env=env, stdout=log, stderr=subprocess.STDOUT), j, log)
        for gpu, (p, j, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                print(f"=== GPU {gpu}: {j['run']} exited {p.returncode}", flush=True)
                del running[gpu]
        time.sleep(5)
    return picked


if __name__ == "__main__":
    main()
