"""Generate notebooks/colab.ipynb and notebooks/kaggle.ipynb (run after editing the cells here).

  python scripts/make_notebooks.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from rft.kaggle_stages import SAT_STAGES  # noqa: E402


def _pin(req_file, pkg):
    """The version pinned for pkg (`pkg==X`) in a requirements file: the setup cell asserts it after pip."""
    m = re.search(rf"^{re.escape(pkg)}==(\S+)", (ROOT / req_file).read_text(), re.M)
    if not m:
        raise SystemExit(f"{req_file} must pin {pkg}==<version>")
    return m.group(1)


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def notebook(cells, accelerator):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "accelerator": "GPU"}
    if accelerator == "kaggle":
        meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    else:
        meta["colab"] = {"provenance": [], "gpuType": "T4"}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


STAGES = '''
# ---- stages run in order, stopping on the first failure (a single string also works) -----
# valid: benchmark | features | lp | ft | lpft | ft_zs | seeds | wise | analysis__SAT_VALID__
STAGES = ["features", "lp", "benchmark"]
BACKBONE = "dinov2_vitb14"          # dinov2_vitb14 | clip_vitb16
TRAIN_SUBSET = 40000                # None = full train (76,863); BUDGET.md recommends 40000
GRID_INDEX = [0, 1, 2]              # which lrs of the config grid to run (ft / lpft stages)
BEST_LR = None                      # seeds stage: per-method lr from analysis/selected.csv,
                                    #   e.g. {"ft": 3e-5, "lpft": 1e-5} (CLIP may add "ft_zs")
SEEDS = [1, 2]                      # seeds stage
WISE_RUN = None                     # wise stage: an LP-FT run name or a list (one per seed),
                                    #   e.g. "lpft_dinov2_vitb14_lr1e-05_s0_n40000"
EXTRA = ""                          # extra finetune flags, e.g. "--grad_checkpointing --batch_size 16"
__SAT_PARAMS__'''

SAT_VALID = '''
# satellite round (rft/kaggle_stages.py; full train, configs/<key>.yaml, BACKBONE/TRAIN_SUBSET/GRID_INDEX unused):
#   session0 | satA | satB | satC | satP'''

SAT_PARAMS = '''SAT_ROBUST = None                   # satB/satC: "lpft" | "wise", DINOv3-sat's id_val-selected robust variant (seeds 1-2)
AFRICA_BACKBONE = None              # satC: backbone key for the Africa region x class reweighted FT (chosen by hand)
CLIP_FULL = ["clip_vitl14"]         # satB/satC: CLIP keys that ALSO get FT, ft_zs, LP-FT, WiSE, wise_zs (clip_vitl14
                                    #   always does; the others: features, LP, zero-shot only)
'''


def stages_cell(sat):
    return (STAGES.replace("__SAT_VALID__", SAT_VALID if sat else "")
            .replace("__SAT_PARAMS__", SAT_PARAMS if sat else ""))



# where Kaggle mounts an attached input; shared with scripts/kaggle_api.py's fetch kernel
RESOLVE_INPUT = '''
def resolve_input(ref, root="/kaggle/input"):
    """'owner/slug' of an attached notebook output or dataset -> its mount dir; a path is returned as is."""
    if ref.startswith("/"):
        return ref
    owner, slug = ref.split("/")
    for p in (f"{root}/notebooks/{owner}/{slug}", f"{root}/datasets/{owner}/{slug}", f"{root}/{slug}"):
        if os.path.isdir(p):
            return p
    hits = sorted(h for depth in range(1, 4) for h in glob.glob(f"{root}/{'*/' * depth}{slug}") if os.path.isdir(h))
    if hits:
        return hits[0]
    raise SystemExit(f"{ref} is not mounted under {root}: attach it as an input")
'''


def stage_cell(gpus_flag, disk_dir, sat=False):
    return '''
import json, os, subprocess, sys, time
SAT_STAGES = __SAT_STAGES__
VALID = ("benchmark", "features", "lp", "ft", "lpft", "ft_zs", "seeds", "wise", "analysis") + SAT_STAGES
stages = [STAGES] if isinstance(STAGES, str) else list(STAGES)
if any(s not in VALID for s in stages):
    raise SystemExit(f"unknown stage in {stages}; valid: {' | '.join(VALID)}")
if any(s in SAT_STAGES for s in stages):   # bad satellite parameters stop the commit before anything runs
    from rft import kaggle_stages
    kaggle_stages.validate(stages, globals().get("SAT_ROBUST"), globals().get("AFRICA_BACKBONE"),
                           tuple(globals().get("CLIP_FULL") or ()))
T_START = globals().get("T0") or time.time()   # MAX_HOURS budgets everything since T0 (setup cell)
DEADLINE = T_START + MAX_HOURS * 3600 if MAX_HOURS else None   # one absolute deadline for the whole commit
MIN_HOURS = 0.25                               # skip remaining stages when less than this is left
DISK_DIR, DISK_WARN_GB = __DISK__, 17          # Kaggle saves at most 20 GB of /kaggle/working
cfg = f"configs/{BACKBONE}.yaml"
sub = f"--train_subset {TRAIN_SUBSET}" if TRAIN_SUBSET else ""
tag = f"_n{TRAIN_SUBSET}" if TRAIN_SUBSET else ""
common = f"--data_dir {DATA} --out_dir {OUT}"

def hours_left():
    return (DEADLINE - time.time()) / 3600 if DEADLINE else None

def deadline():   # every job of every sweep gets the same DEADLINE: finetune stops cleanly (resumable) before
    # an epoch that would end after it, and sweep defers jobs that would start with < 10 min left
    return f"--deadline {DEADLINE:.0f}" if DEADLINE else ""

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed with exit code {r.returncode}")

def disk(when):
    if not DISK_DIR:
        return
    total = 0
    for root, _, files in os.walk(DISK_DIR):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    gb = total / 1e9
    print(f"[disk] {DISK_DIR}: {gb:.1f} GB {when}", flush=True)
    if gb > DISK_WARN_GB:
        bar = "!" * 88
        print(f"{bar}\\n!!! WARNING: {DISK_DIR} holds {gb:.1f} GB, over {DISK_WARN_GB} GB. Kaggle saves at most "
              f"20 GB of output;\\n!!! remove files you do not need before this commit ends.\\n{bar}", flush=True)

def run_stage(STAGE):
    if STAGE == "benchmark":   # exact T4 throughput + peak memory, AMP, +/- grad checkpointing
        sh(f"python scripts/benchmark.py --train_batch 32 64 --out {OUT}")
    elif STAGE == "features":  # frozen features for all 5 splits (cached; reruns skip finished splits)
        sh(f"python -m rft.features --backbone {BACKBONE} --data_dir {DATA} --out {FEAT}/{BACKBONE}")
    elif STAGE == "lp":        # CPU logistic regression on the cached features, C swept on id_val
        sh(f"python -m rft.linear_probe --backbone {BACKBONE} --features_dir {FEAT}/{BACKBONE} {common} {sub}")
    elif STAGE in ("ft", "lpft", "ft_zs"):
        idx = " ".join(map(str, GRID_INDEX))
        sh(f"python -m rft.sweep {cfg} --method {STAGE} --index {idx} {sub} __GPUS__ {deadline()} "
           f"-- {common} --ckpt_dir {CKPT} {EXTRA}")
    elif STAGE == "seeds":     # extra seeds at each method's own selected lr
        if not isinstance(BEST_LR, dict) or not BEST_LR or not set(BEST_LR) <= {"ft", "lpft", "ft_zs"}:
            raise SystemExit('BEST_LR must be a per-method dict, e.g. {"ft": 3e-5, "lpft": 1e-5}, '
                             'with each lr taken from analysis/selected.csv')
        for method, lr in BEST_LR.items():
            sh(f"python -m rft.sweep {cfg} --method {method} --lr {lr} --seeds {' '.join(map(str, SEEDS))} --all "
               f"{sub} __GPUS__ {deadline()} -- {common} --ckpt_dir {CKPT} {EXTRA}")
    elif STAGE == "wise":      # theta0 = pretrained + LP head, theta1 = each LP-FT run's best.pt
        runs = [WISE_RUN] if isinstance(WISE_RUN, str) else list(WISE_RUN or [])
        if not runs:
            raise SystemExit('WISE_RUN must name the LP-FT run(s), e.g. "lpft_dinov2_vitb14_lr1e-05_s0_n40000"')
        unfinished = []
        for run in runs:   # only finished runs: an incomplete run's best.pt is not the run's result
            info = os.path.join(OUT, run, "run.json")
            status = json.load(open(info)).get("status") if os.path.exists(info) else "missing"
            if status != "done":
                print(f"!!! wise: skipping {run} (run.json status: {status})", flush=True)
                unfinished.append(f"{run} ({status})")
                continue
            sh(f"python -m rft.wise --backbone {BACKBONE} --lp_head {OUT}/lp_{BACKBONE}{tag}/head.pt "
               f"--ft_ckpt {CKPT}/{run}/best.pt --run wise_{run} {common}")
        if unfinished:
            raise SystemExit(f"wise skipped LP-FT runs that are not done: {', '.join(unfinished)}")
    elif STAGE == "analysis":
        sh(f"python -m rft.analysis --outputs {OUT} --data_dir {DATA} --out {OUT}/../analysis")
    elif STAGE in SAT_STAGES:  # rft/kaggle_stages.py: job graph over both GPUs; checkpoints/features on SCRATCH
        from rft import kaggle_stages
        scratch = globals().get("SCRATCH") or WORK
        kaggle_stages.run_stage(STAGE, kaggle_stages.Ctx(
            data=DATA, out=OUT, work=WORK, ckpt=f"{scratch}/checkpoints", feat=f"{scratch}/features",
            logs=f"{WORK}/logs", deadline=DEADLINE, extra=EXTRA, robust=globals().get("SAT_ROBUST"),
            africa=globals().get("AFRICA_BACKBONE"), clip_full=tuple(globals().get("CLIP_FULL") or ()),
            gpus=__SAT_GPUS__, dry_run=bool(globals().get("DRY_RUN"))))

results, error = {}, None
for i, stage in enumerate(stages):
    left = hours_left()
    if left is not None and left < MIN_HOURS:
        print(f"!!! {left:.2f} h of MAX_HOURS={MAX_HOURS} left (< {MIN_HOURS} h): skipping {', '.join(stages[i:])}")
        for s in stages[i:]:
            results[s] = ("skipped (budget)", None)
        break
    print(f"\\n==== stage {stage}" + (f" ({left:.2f} h of budget left)" if left is not None else ""), flush=True)
    disk(f"before {stage}")
    t = time.time()
    try:
        run_stage(stage)
        results[stage] = ("ok", time.time() - t)
    except (SystemExit, Exception) as e:
        error = e
        results[stage] = (f"failed: {e}", time.time() - t)
    disk(f"after {stage}")
    if error:
        break

print("\\n==== summary " + "=" * 70)
for s in stages:
    status, secs = results.get(s, ("not run", None))
    print(f"  {s:<10} {'-' if secs is None else f'{secs / 3600:6.2f} h'}   {status}")
print(f"  total {(time.time() - T_START) / 3600:.2f} h since start" + (f" (MAX_HOURS={MAX_HOURS})" if MAX_HOURS else ""))
runs_csv = os.path.join(os.path.dirname(os.path.normpath(OUT)), "analysis", "runs.csv")
if os.path.exists(runs_csv):
    import pandas as pd
    print(f"\\n{runs_csv}:")
    print(pd.read_csv(runs_csv).to_string(index=False))
if error:
    raise SystemExit(f"stopped after a failed stage: {error}")
'''.replace("__GPUS__", gpus_flag).replace("__DISK__", disk_dir).replace(
        "__SAT_STAGES__", repr(SAT_STAGES) if sat else "()").replace(
        "__SAT_GPUS__", '("0", "1")')


# ------------------------------------------------------------------------------- Colab
colab = [
    md('''
# CS670 robust fine-tuning on FMoW-WILDS (Colab)

Runtime -> Change runtime type -> **T4 GPU**. Run the cells top to bottom; pick `STAGES` in the stage cell.

**Code:** there is no GitHub remote. On the Mac run `git archive --format=zip -o code.zip HEAD` in the repo
and upload `code.zip` to `MyDrive/cs670/code.zip` (or drag it into the Colab file pane at `/content/code.zip`).

**Data:** the first session builds the compact dataset inside Colab (streams the 54 GB WILDS tarball, never
stores it; ~20-40 min) and copies it to `MyDrive/cs670-fmow/compact/` (5.2 GB). Later sessions just copy
it from Drive to local disk.

**Persistence:** outputs and checkpoints are written straight to Drive (`MyDrive/cs670/`), so a dead session
loses at most the current epoch. Rerunning the same stage resumes from `last.pt` and skips finished runs.
Drive's free 15 GB: each finished FT run keeps `best.pt` + `final.pt` (~0.7 GB); `last.pt` (~1 GB) is
deleted when a run finishes.
'''),
    code('''
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount("/content/drive")
'''),
    code('''
# ---- paths ---------------------------------------------------------------------------------
import os, shutil, zipfile, glob
DRIVE = "/content/drive/MyDrive"
DRIVE_DATA = f"{DRIVE}/cs670-fmow/compact"
WORK = f"{DRIVE}/cs670"                # persisted outputs/checkpoints/features
CODE = "/content/code"
DATA = "/content/fmow/compact"         # local disk copy (fast random access)
OUT, CKPT, FEAT = f"{WORK}/outputs", f"{WORK}/checkpoints", f"{WORK}/features"
MAX_HOURS = None                       # e.g. 3.5: one deadline 3.5 h after the stage cell starts; jobs stop
                                       #   cleanly (resumable) before it
os.makedirs(WORK, exist_ok=True)

# ---- code: unzip code.zip (uploaded to Drive or to /content) ------------------------------
src = next((p for p in [f"{WORK}/code.zip", "/content/code.zip"] if os.path.exists(p)), None)
assert src, "upload code.zip (git archive --format=zip -o code.zip HEAD) to MyDrive/cs670/ or /content/"
shutil.rmtree(CODE, ignore_errors=True)
zipfile.ZipFile(src).extractall(CODE)
inner = glob.glob(f"{CODE}/**/rft/__init__.py", recursive=True)[0]
CODE = os.path.dirname(os.path.dirname(inner))
%cd {CODE}
!pip -q install -r requirements-cloud.txt
!python -c "import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available())"
'''),
    md('''
## Data bootstrap
Copies the compact data from Drive if it is there; otherwise builds it here with `scripts/prepare_fmow.py`
in a single streaming pass (split list from the committed `scripts/fmow_v1.1_metadata.parquet`,
cross-checked against the tarball's own csvs; split counts are verified and must match WILDS), then
saves it to Drive for later sessions.
'''),
    code('''
import subprocess, shutil, os
def have_data(d):
    return os.path.exists(f"{d}/metadata.parquet") and all(
        os.path.exists(f"{d}/images/{s}.zip") for s in ["train", "id_val", "id_test", "val", "test"])

if have_data(DATA):
    print("local data already present:", DATA)
elif have_data(DRIVE_DATA):
    print("copying compact data from Drive to local disk ...")
    shutil.copytree(DRIVE_DATA, DATA, dirs_exist_ok=True)
else:
    free = shutil.disk_usage("/content").free / 1e9
    print(f"free local disk: {free:.0f} GB")
    assert free > 15, "need ~6 GB for the compact data plus room for features/outputs"
    URL = "https://huggingface.co/datasets/pangwei/wilds-fmow/resolve/401e7c233898df2005ad4c680720407912f30854/fmow_v1.1.tar.gz"
    cmd = (f"python scripts/prepare_fmow.py --tar {URL} --metadata scripts/fmow_v1.1_metadata.parquet "
           f"--out {DATA} --meta_dir /content/fmow/meta --skip_wilds_check --workers {os.cpu_count()}")
    print("$", cmd)
    r = subprocess.run(cmd, shell=True)
    assert r.returncode == 0, "prepare_fmow failed (see log above); nothing was copied to Drive"
    print("saving compact data to Drive for later sessions ...")
    shutil.copytree(DATA, DRIVE_DATA, dirs_exist_ok=True)
assert have_data(DATA)
import pandas as pd
print(pd.read_parquet(f"{DATA}/metadata.parquet").split.value_counts())
'''),
    md('''
## Run a stage
Order: `benchmark` (once) -> `features` -> `lp` (both cheap; can also run on the Mac) -> `ft` and `lpft`
(seed 0 over the lr grid) -> `analysis` (pick lr on id_val) -> `seeds` -> `wise` (per LP-FT seed) -> `analysis`.
`STAGES` in the cell above run in order, stopping on the first failure. A Colab T4 runs one job at a time.
'''),
    code(stages_cell(sat=False)),
    code(stage_cell("", "None")),
]

# ------------------------------------------------------------------------------- Kaggle
kaggle = [
    md('''
# CS670 robust fine-tuning on FMoW-WILDS (Kaggle)

Settings: Accelerator **GPU T4 x2**, Internet **on** (for the pretrained weights from the HF hub).

**Inputs** (Add Input):
1. the code: on the Mac `git archive --format=zip -o code.zip HEAD`, upload `code.zip` as a Kaggle dataset
   (Kaggle unzips it; the cell below finds `rft/` anywhere under `/kaggle/input`).
2. the data: either the compact dataset uploaded as a Kaggle dataset (folder with `metadata.parquet` +
   `images/`), or, if none is attached, the bootstrap cell builds it into `/kaggle/working/fmow/compact`
   (streams the WILDS tarball; then **Save Version** and attach this notebook's output as the data input
   next time).
3. optional: a previous version of this notebook's output, to resume unfinished runs (set `RESUME_FROM`).

**Persistence:** Kaggle keeps `/kaggle/working` (outputs, checkpoints, features, up to 20 GB) only from
**Save Version -> Save & Run All (Commit)**, which runs headless for up to 12 h. So each commit runs a list
of `STAGES` in order, stopping on the first failure. `MAX_HOURS = 11` is the budget for the whole commit,
counted from the setup cell: it becomes one absolute deadline (`T0 + MAX_HOURS`) that every finetune job
gets as `--deadline`, so a job that starts late cannot overrun the session. Jobs stop cleanly before an
epoch that would end after it (the next version resumes from `last.pt`); jobs that would start with under
10 min left are deferred; stages are skipped when under 0.25 h is left. Each sweep ends with a per-job
table (done / stopped-at-deadline / deferred / failed) and fails the stage if any job failed. Each stage prints disk use of
`/kaggle/working` before and after; the commit ends with a summary. T4 x2 = two jobs in parallel (`--gpus 0,1`).

**Version chain:** v1 builds the data and runs `features`, `lp`, `benchmark` (the default `STAGES`).
Every later version attaches the previous version's output as an input, sets `RESUME_FROM` to it, and
sets `STAGES` to the next stages.

**Satellite round** (`session0`, `satA`, `satB`, `satC`, `satP`; `rft/kaggle_stages.py`): each stage is a job graph
scheduled one job per GPU under the same deadline; weight caches, checkpoints and features live on `SCRATCH`
(not saved), and at the end only the checkpoints a later version needs (unfinished runs' `last.pt`, `final.pt`
of runs whose WiSE has not run) are copied to `/kaggle/working/checkpoints`. Chain: `session0` alone; `satA`
(data attached); `satB` and `satC` resume from the previous complete satellite version and carry its unfinished
jobs over; `satP` (Prithvi) runs on its own chain. Job failures are listed in `outputs/<stage>_status.json` and do
not fail the commit (so the next version can resume from it).
'''),
    code('''
import time
T0 = time.time()     # MAX_HOURS counts from here: data build + all stages of this commit
!nvidia-smi --query-gpu=name,memory.total --format=csv
import os, glob, shutil, subprocess
WORK = "/kaggle/working"
OUT, CKPT, FEAT = f"{WORK}/outputs", f"{WORK}/checkpoints", f"{WORK}/features"
MAX_HOURS = 11       # budget for the whole commit (Kaggle stops at 12 h)
RESUME_FROM = None   # "owner/notebook-slug" of an attached previous output (or its /kaggle/input/... path)

__RESOLVE_INPUT__
# the code dataset, never a previous version's output copy of it (marked .notebook_copy)
inner = sorted(p for p in glob.glob("/kaggle/input/**/rft/__init__.py", recursive=True)
               if not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), ".notebook_copy")))
assert inner, "attach the code dataset (code.zip from git archive)"
src = os.path.dirname(os.path.dirname(inner[0]))
CODE = f"{WORK}/code"
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(src, CODE)
open(f"{CODE}/.notebook_copy", "w").close()
%cd {CODE}

# ---- scratch disk, NOT saved (Kaggle saves only /kaggle/working, max 20 GB): weight caches + the satellite
# stages' checkpoints and features. The largest of these candidates wins.
def pick_scratch():
    best = None
    for d in ("/kaggle/temp", "/kaggle/tmp", "/tmp"):
        try:
            os.makedirs(d, exist_ok=True)
            free = shutil.disk_usage(d).free
        except OSError:
            continue
        print(f"scratch candidate {d}: {free / 1e9:.0f} GB free")
        if best is None or free > best[1]:
            best = (d, free)
    return f"{best[0]}/rft"
SCRATCH = pick_scratch()
os.makedirs(SCRATCH, exist_ok=True)
os.environ["RFT_CACHE_DIR"] = f"{SCRATCH}/cache"   # Satlas weights, SkyCLIP (4.5 GB zip -> slim state dict)
os.environ["HF_HOME"] = f"{SCRATCH}/hf"            # timm / open_clip / Prithvi downloads
os.environ["TORCH_HOME"] = f"{SCRATCH}/torch"
print(f"SCRATCH = {SCRATCH}; {WORK}: {shutil.disk_usage(WORK).free / 1e9:.0f} GB free")

# ---- packages: never replace the image's CUDA torch. requirements-cloud.txt is installed under constraints
# pinning the image's torch/torchvision/numpy (pip fails instead of swapping them); open_clip_torch declares
# torch>=2.6, so it is installed with --no-deps (its other deps are in requirements-cloud.txt).
import importlib.metadata as md
pins = []
for p in ("torch", "torchvision", "torchaudio", "numpy"):
    try:
        pins.append(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        pass
TORCH_BEFORE = md.version("torch")
open("/tmp/rft_constraints.txt", "w").write("\\n".join(pins) + "\\n")
print("constraints:", pins)
!pip -q install -r requirements-cloud.txt -c /tmp/rft_constraints.txt
!pip -q install --no-deps -r requirements-cloud-nodeps.txt
assert md.version("torch") == TORCH_BEFORE, f"pip replaced torch {TORCH_BEFORE} with {md.version('torch')}"
from packaging.version import Version
# `!pip` failures do not stop this cell: check the pins here so a broken install fails setup, not a job hours later
assert md.version("timm") == "__TIMM__", f"timm {md.version('timm')} != __TIMM__: pip install failed?"
assert md.version("open_clip_torch") == "__OPEN_CLIP__", (
    f"open_clip_torch {md.version('open_clip_torch')} != __OPEN_CLIP__: pip install failed?")
if Version(TORCH_BEFORE.split("+")[0]) < Version("2.6"):
    print(f"!!! torch {TORCH_BEFORE} < 2.6, which open_clip_torch __OPEN_CLIP__ declares: session0 shows whether CLIP/SkyCLIP work")
import timm, open_clip   # raises here (setup) if either cannot be imported
!python -c "import torch, timm, open_clip; print('torch', torch.__version__, 'timm', timm.__version__, 'open_clip', open_clip.__version__, 'gpus', torch.cuda.device_count())"

if RESUME_FROM:
    RESUME_FROM = resolve_input(RESUME_FROM)
    print("RESUME_FROM =", RESUME_FROM)
    for d in ("outputs", "checkpoints", "features"):
        if os.path.isdir(f"{RESUME_FROM}/{d}"):
            shutil.copytree(f"{RESUME_FROM}/{d}", f"{WORK}/{d}", dirs_exist_ok=True)
'''.replace("__RESOLVE_INPUT__", RESOLVE_INPUT.strip()).replace("__TIMM__", _pin("requirements-cloud.txt", "timm")).replace(
        "__OPEN_CLIP__", _pin("requirements-cloud-nodeps.txt", "open_clip_torch"))),
    code('''
# ---- data: attached dataset, else build it here ----------------------------------------------
def have_data(d):
    return os.path.exists(f"{d}/metadata.parquet") and all(
        os.path.exists(f"{d}/images/{s}.zip") for s in ["train", "id_val", "id_test", "val", "test"])

found = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/metadata.parquet", recursive=True)
         if "rft" not in p and have_data(os.path.dirname(p))]
if found:
    DATA = found[0]   # read-only input; zips are opened read-only, nothing is written there
elif have_data(f"{WORK}/fmow/compact"):
    DATA = f"{WORK}/fmow/compact"
else:
    DATA = f"{WORK}/fmow/compact"
    free = shutil.disk_usage(WORK).free / 1e9
    print(f"free disk under {WORK}: {free:.0f} GB")
    URL = "https://huggingface.co/datasets/pangwei/wilds-fmow/resolve/401e7c233898df2005ad4c680720407912f30854/fmow_v1.1.tar.gz"
    cmd = (f"python scripts/prepare_fmow.py --tar {URL} --metadata scripts/fmow_v1.1_metadata.parquet "
           f"--out {DATA} --meta_dir /tmp/fmow_meta --skip_wilds_check --workers {os.cpu_count()}")
    print("$", cmd)
    assert subprocess.run(cmd, shell=True).returncode == 0, "prepare_fmow failed"
print("DATA =", DATA)
import pandas as pd
print(pd.read_parquet(f"{DATA}/metadata.parquet").split.value_counts())
'''),
    code(stages_cell(sat=True)),
    code(stage_cell("--gpus 0,1", "WORK", sat=True)),
]


# parameters a scripted Kaggle run may set (scripts/kaggle_api.py launch); each is one `NAME = ...` line above
PARAMS = ("STAGES", "BACKBONE", "TRAIN_SUBSET", "GRID_INDEX", "BEST_LR", "SEEDS", "WISE_RUN", "EXTRA",
          "MAX_HOURS", "RESUME_FROM", "SAT_ROBUST", "AFRICA_BACKBONE", "CLIP_FULL")


def kaggle_notebook(params):
    """The Kaggle notebook with each `NAME = ...` parameter line replaced by `NAME = repr(value)`."""
    import copy
    import re
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise ValueError(f"unknown notebook parameters: {sorted(unknown)}")
    cells = copy.deepcopy(kaggle)
    for name, value in params.items():
        pat = re.compile(rf"^{name} = .*$", re.M)
        hits = [c for c in cells if c["cell_type"] == "code" and pat.search("".join(c["source"]))]
        if len(hits) != 1 or len(pat.findall("".join(hits[0]["source"]))) != 1:
            raise ValueError(f"parameter {name} must be assigned on exactly one line of the notebook")
        src = pat.sub(lambda m: f"{name} = {value!r}   # set by scripts/kaggle_api.py", "".join(hits[0]["source"]))
        hits[0]["source"] = src.splitlines(keepends=True)
    return notebook(cells, "kaggle")


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    (out / "colab.ipynb").write_text(json.dumps(notebook(colab, "colab"), indent=1) + "\n")
    (out / "kaggle.ipynb").write_text(json.dumps(notebook(kaggle, "kaggle"), indent=1) + "\n")
    print("wrote", out / "colab.ipynb", out / "kaggle.ipynb")


if __name__ == "__main__":
    main()
