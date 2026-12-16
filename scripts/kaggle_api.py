"""Drive Kaggle from the Mac: publish the code, launch GPU runs, fetch results (wraps the `kaggle` CLI).

  python scripts/kaggle_api.py push-code
      git HEAD (git archive) -> a new version of the code dataset; waits until it is ready and checks
      that it holds exactly one rft/__init__.py.
  python scripts/kaggle_api.py fetch --from owner/slug --name v1
      pushes a private CPU kernel that attaches owner/slug (an API-made kernel's latest output, or a
      dataset) and copies it minus checkpoints/, *.pt, fmow/, features/ and code/ (except
      code/sweep_*.log), waits, downloads it into kaggle_runs/v1/ and prints the manifest (files, run.json
      statuses).
  python scripts/kaggle_api.py launch --name cs670-run3 --stages seeds wise analysis \\
      --resume-from owner/slug --best-lr ft=3e-5,lpft=1e-5 --wise-seeds 0 1 2 --train-subset none
      pushes a private GPU T4 x2 kernel (internet on) running notebooks/kaggle.ipynb with those parameters
      (built by scripts/make_notebooks.py, the one source of the stage commands); --dry-run writes the
      kernel folder and prints the commands without pushing.
  python scripts/kaggle_api.py launch --name cs670-sat0 --stages session0 --data owner/cs670-run2 [--dry-run]
  python scripts/kaggle_api.py launch --name cs670-satb --stages satB --resume-from owner/cs670-sata \\
      --data owner/cs670-run2 --sat-robust wise
      satellite stages (rft/kaggle_stages.py; --data required); --resume-from must be a COMPLETE kernel version.
  python scripts/kaggle_api.py launch --name cs670-satp --stages satP --data mate/fmow-compact \\
      --code-dataset mate/cs670-code
      Prithvi on a teammate's account: his own copy of the compact data and of the code dataset.
  python scripts/kaggle_api.py status cs670-run3
  python scripts/kaggle_api.py download cs670-run3 --name run3      # skips checkpoints/*.pt/data unless --all

Kernels pushed here are private and their slugs start with "cs670-", so a notebook made in the web UI is
never overwritten. Kernel folders are written to kaggle_runs/_kernels/<slug>/.

Notebooks made in the Kaggle web UI are invisible to the API (it reports no versions: `kernels status` /
`output` 404 and they are rejected as kernel sources). To continue from one, create a dataset from its
Output in the web UI (New Dataset) and pass that dataset's owner/slug. Verified mounts inside a kernel:
/kaggle/input/notebooks/<owner>/<slug> (kernel output), /kaggle/input/datasets/<owner>/<slug> (dataset).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import make_notebooks  # noqa: E402

CODE_DATASET = "minatonamikaze02/computer-vision"
RUNS_DIR = ROOT / "kaggle_runs"
SLUG_PREFIX = "cs670-"
GPU_SHAPE = "NvidiaTeslaT4"       # GPU T4 x2
EXCLUDE_DIRS = ("checkpoints", "fmow", "features", "code")   # code/ except its sweep logs (sweeps run there)
# matches the output files worth downloading: everything except the above and *.pt
KEEP_PATTERN = r"^(?!(?:checkpoints|fmow|features)/)(?!code/(?!sweep_[^/]*\.log$))(?!.*\.pt$)"
DONE = {"COMPLETE"}
from rft.kaggle_stages import SAT_KEYS, SAT_STAGES  # noqa: E402
SAT_MAX_HOURS = 11.5                               # default budget of a satellite-stage commit (Kaggle stops at 12 h)
STAGE_CHOICES = ["benchmark", "features", "lp", "ft", "lpft", "ft_zs", "seeds", "wise", "analysis", *SAT_STAGES]
FAILED = {"ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}


def owner():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]


def kernel_ref(slug):
    return slug if "/" in slug else f"{owner()}/{slug}"


def kernel_url(ref):
    return f"https://www.kaggle.com/code/{ref}"


def check_slug(slug):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{3,48}", slug) or not slug.startswith(SLUG_PREFIX):
        raise SystemExit(f"kernel name {slug!r}: use lowercase letters, digits and '-', starting with "
                         f"{SLUG_PREFIX!r} (so a notebook made in the web UI is never overwritten)")
    return slug


def kaggle(*args, capture=True, check=True):
    cmd = ["kaggle", *map(str, args)]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if check and r.returncode != 0:
        out = (r.stdout or "") + (r.stderr or "")
        raise SystemExit(f"$ {' '.join(cmd)}\n{out.strip()}")
    return (r.stdout or "") + (r.stderr or "")


# ------------------------------------------------------------------------------- kernels
def kernel_metadata(slug, code_file, kernel_type, gpu, dataset_sources=(), kernel_sources=()):
    meta = dict(id=f"{owner()}/{slug}", title=slug, code_file=code_file, language="python",
                kernel_type=kernel_type, is_private=True, enable_gpu=gpu, enable_tpu=False,
                enable_internet=True, dataset_sources=list(dataset_sources), kernel_sources=list(kernel_sources),
                competition_sources=[], model_sources=[])
    if gpu:
        meta["machine_shape"] = GPU_SHAPE
    return meta


def write_kernel(slug, files, meta):
    d = RUNS_DIR / "_kernels" / slug
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return d


def push_kernel(folder):
    """Saves a version without running first, so invalid inputs stop us before a session starts, then runs."""
    out = kaggle("kernels", "push", "-p", folder, "--no-run")
    bad = re.search(r"not valid \w+ sources.*", out)
    if bad or "error" in out.lower():
        raise SystemExit(f"{out.strip()}\nnot run. Notebooks made in the Kaggle web UI cannot be attached through "
                         "the API: in the web UI, open that notebook's Output and create a dataset from it "
                         "(New Dataset), then pass the dataset's owner/slug instead.")
    out = kaggle("kernels", "push", "-p", folder)
    print(out.strip())
    m = re.search(r"version (\d+)", out, re.I)
    return int(m.group(1)) if m else None


def is_dataset(ref):
    r = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True)
    return r.returncode == 0 and "ready" in r.stdout


def sources(ref):
    """(dataset_sources, kernel_sources) attaching ref, a dataset or a notebook's latest output."""
    return ([ref], []) if is_dataset(ref) else ([], [ref])


def kernel_status(ref):
    out = kaggle("kernels", "status", ref)
    m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
    if not m:
        raise SystemExit(f"cannot parse kernel status: {out.strip()}")
    return m.group(1).upper()


def wait_kernel(ref, poll=20, timeout_h=12.5):
    t0, last, misses = time.time(), None, 0
    while True:
        try:
            st = kernel_status(ref)
        except SystemExit as e:   # a just-pushed version can take a moment to appear
            misses += 1
            if misses > 10:
                raise
            print(f"status not available yet ({str(e).splitlines()[-1]})", flush=True)
            time.sleep(poll)
            continue
        if st != last:
            print(f"[{time.strftime('%H:%M:%S')}] {ref}: {st}", flush=True)
            last = st
        if st in DONE or st in FAILED:
            return st
        if time.time() - t0 > timeout_h * 3600:
            raise SystemExit(f"{ref} still {st} after {timeout_h} h")
        time.sleep(poll)


def download_output(ref, dest, pattern=KEEP_PATTERN):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", ref, "-p", dest, "-o", "-q", "--page-size", "200"]
    if pattern:
        args += ["--file-pattern", pattern]
    kaggle(*args)
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    print(f"downloaded {len(files)} files ({sum(p.stat().st_size for p in files) / 1e6:.1f} MB) to {dest}")
    return files


# ------------------------------------------------------------------------------- fetch
FETCH_SCRIPT = '''
# generated by scripts/kaggle_api.py fetch: copy an attached notebook output minus heavy files, print a manifest
import glob, json, os, shutil
SRC = __SRC__
INPUT, WORKING = "/kaggle/input", "/kaggle/working"
EXCLUDE_DIRS = __EXCLUDE__

__RESOLVE_INPUT__


def keep(rel):
    top = rel.split("/")[0]
    if rel.endswith(".pt") or ("/" not in rel and rel.startswith("__")):   # __results__.html etc.: Kaggle's
        return False
    if top == "code":
        return "/" not in rel[5:] and rel[5:].startswith("sweep_") and rel.endswith(".log")
    return top not in EXCLUDE_DIRS


def main():
    print("inputs:")
    for p in sorted(glob.glob(f"{INPUT}/*/*/*")) + sorted(glob.glob(f"{INPUT}/*/*")):
        print("  ", p)
    src = resolve_input(SRC, INPUT)
    print("MOUNT", src, flush=True)
    copied, skipped = [], {}
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            path = os.path.join(root, f)
            rel = os.path.relpath(path, src)
            size = os.path.getsize(path)
            if keep(rel):
                os.makedirs(os.path.dirname(os.path.join(WORKING, rel)) or WORKING, exist_ok=True)
                shutil.copy2(path, os.path.join(WORKING, rel))
                copied.append(dict(path=rel, bytes=size))
            else:
                key = rel.split("/")[0] if "/" in rel else rel
                n, b = skipped.get(key, (0, 0))
                skipped[key] = (n + 1, b + size)
    runs = {}
    for info in sorted(glob.glob(f"{src}/outputs/**/run.json", recursive=True)):
        try:
            r = json.load(open(info))
        except ValueError as e:
            r = dict(status=f"unreadable: {e}")
        runs[os.path.relpath(os.path.dirname(info), f"{src}/outputs")] = dict(
            status=r.get("status"), stop_reason=r.get("stop_reason"), epoch=r.get("epoch"),
            best_acc=r.get("best_acc"), method=r.get("method"))
    compact = f"{src}/fmow/compact"
    manifest = dict(source=SRC, mount=src, copied=copied,
                    skipped={k: dict(files=n, bytes=b) for k, (n, b) in sorted(skipped.items())},
                    fmow_compact=sorted(os.listdir(compact)) if os.path.isdir(compact) else None,
                    runs=runs)
    with open(f"{WORKING}/manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps(manifest, indent=1))


main()
'''


def fetch_script(src):
    return (FETCH_SCRIPT.strip() + "\n").replace("__SRC__", repr(src)).replace(
        "__EXCLUDE__", repr(EXCLUDE_DIRS)).replace("__RESOLVE_INPUT__", make_notebooks.RESOLVE_INPUT.strip())


def print_manifest(m):
    print(f"\nsource {m['source']} mounted at {m['mount']}")
    print(f"copied {len(m['copied'])} files ({sum(c['bytes'] for c in m['copied']) / 1e6:.1f} MB):")
    for c in m["copied"]:
        print(f"  {c['bytes'] / 1e6:9.2f} MB  {c['path']}")
    print("skipped:")
    for k, v in m["skipped"].items():
        print(f"  {v['files']:6d} files {v['bytes'] / 1e9:7.2f} GB  {k}")
    print("fmow/compact:", m["fmow_compact"])
    print("runs:")
    for run, r in m["runs"].items():
        print(f"  {run:<45} {r['status']!s:<11} epoch {r['epoch']!s:<4} best {r['best_acc']!s:<20} "
              f"{r['stop_reason'] or ''}")


def cmd_fetch(a):
    name = re.sub(r"[^a-z0-9-]+", "-", a.name.lower()).strip("-")
    slug = check_slug(f"{SLUG_PREFIX}fetch-{name}")
    ds, ks = sources(a.src)
    meta = kernel_metadata(slug, "fetch.py", "script", gpu=False, dataset_sources=ds, kernel_sources=ks)
    folder = write_kernel(slug, {"fetch.py": fetch_script(a.src)}, meta)
    ref = kernel_ref(slug)
    version = push_kernel(folder)
    vref = f"{ref}/{version}" if version else ref
    time.sleep(5)
    st = wait_kernel(vref, poll=a.poll)
    dest = RUNS_DIR / a.name
    download_output(ref, dest, pattern=None)
    if st not in DONE:
        raise SystemExit(f"{ref} ended with {st}; its log is in {dest}/{slug}.log")
    print_manifest(json.loads((dest / "manifest.json").read_text()))


# ------------------------------------------------------------------------------- launch
def parse_best_lr(s):
    if not s:
        return None
    out = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        if k.strip() not in ("ft", "lpft", "ft_zs") or not v:
            raise SystemExit(f"--best-lr: expected method=lr with method in ft, lpft, ft_zs, got {part!r}")
        out[k.strip()] = float(v)
    return out


def parse_subset(s):
    return None if str(s).lower() in ("none", "full", "0") else int(s)


def lpft_run_name(backbone, lr, seed, train_subset):
    from rft.finetune import default_run_name   # the name finetune gives the run
    return default_run_name(dict(method="lpft", backbone=backbone, lr=lr, seed=seed, train_subset=train_subset))


def launch_params(a):
    best_lr = parse_best_lr(a.best_lr)
    subset = parse_subset(a.train_subset)
    wise = list(a.wise_runs or [])
    if a.wise_seeds:
        if not best_lr or "lpft" not in best_lr:
            raise SystemExit("--wise-seeds needs the LP-FT lr: --best-lr lpft=<lr>")
        wise += [lpft_run_name(a.backbone, best_lr["lpft"], s, subset) for s in a.wise_seeds]
    if "seeds" in a.stages and not best_lr:
        raise SystemExit("the seeds stage needs --best-lr, e.g. ft=3e-5,lpft=1e-5 (from analysis/selected.csv)")
    if "wise" in a.stages and not wise:
        raise SystemExit("the wise stage needs --wise-runs or --wise-seeds")
    sat = [s for s in a.stages if s in SAT_STAGES]
    if sat and not a.data:
        raise SystemExit(f"satellite stages ({', '.join(sat)}) need --data <owner/slug> holding the compact fMoW data "
                         "(building it would eat the session)")
    if "satC" in a.stages and not a.africa_backbone:
        raise SystemExit("satC needs --africa-backbone <key> (the best OOD-test backbone of satA/satB)")
    if ("satB" in a.stages or "satC" in a.stages) and a.sat_robust not in ("lpft", "wise"):
        raise SystemExit("satB/satC need --sat-robust lpft|wise (DINOv3-sat's id_val-selected robust variant from "
                         "satA; satC carries satB's unfinished jobs over)")
    max_hours = a.max_hours if a.max_hours is not None else (SAT_MAX_HOURS if sat else 11)
    p = dict(STAGES=list(a.stages), BACKBONE=a.backbone, TRAIN_SUBSET=subset, MAX_HOURS=max_hours,
             RESUME_FROM=a.resume_from, EXTRA=a.extra)
    if a.sat_robust:
        p["SAT_ROBUST"] = a.sat_robust
    if a.africa_backbone:
        p["AFRICA_BACKBONE"] = a.africa_backbone
    if a.clip_full is not None:
        p["CLIP_FULL"] = list(a.clip_full)
    if a.grid_index is not None:
        p["GRID_INDEX"] = list(a.grid_index)
    if a.seeds is not None:
        p["SEEDS"] = list(a.seeds)
    if best_lr:
        p["BEST_LR"] = best_lr
    if wise:
        p["WISE_RUN"] = wise
    return p


def preview_commands(nb):
    """exec the notebook's parameter + stage cells with subprocess faked; returns the commands it would run."""
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    setup = cells[0]
    ns = dict(DATA="<DATA>", OUT="/kaggle/working/outputs", CKPT="/kaggle/working/checkpoints",
              FEAT="/kaggle/working/features", WORK="/kaggle/working", SCRATCH="<SCRATCH>",
              DRY_RUN=True)   # satellite stages: plan every job as if each succeeds, touch no files
    for line in setup.splitlines():
        if re.match(r"^(MAX_HOURS|RESUME_FROM) = ", line):
            exec(line, ns)
    exec(cells[-2], ns)
    cmds = []

    class Ok:
        returncode = 0

    def fake_run(cmd, shell=True, **kw):
        cmds.append(cmd)
        return Ok()
    real = subprocess.run
    subprocess.run = fake_run
    try:
        try:
            exec(cells[-1], ns)
        except SystemExit as e:
            print(f"(preview stopped: {e})")
    finally:
        subprocess.run = real
    return cmds


def check_resume_complete(ks):
    """A kernel output to resume from must be a COMPLETE version (a failed/cancelled one may hold half-written
    files); datasets are taken as they are."""
    for ref in ks:
        st = kernel_status(ref)
        if st not in DONE:
            raise SystemExit(f"--resume-from {ref} is {st}, not COMPLETE; pass --allow-incomplete-resume to use it")


def cmd_launch(a):
    slug = check_slug(a.name)
    params = launch_params(a)
    nb = make_notebooks.kaggle_notebook(params)
    ds, ks = sources(a.resume_from) if a.resume_from else ([], [])
    if a.data:   # the compact data (e.g. the output of the version that built it), mounted read-only
        dds, dks = sources(a.data)
        ds, ks = ds + [x for x in dds if x not in ds], ks + [x for x in dks if x not in ks]
    meta = kernel_metadata(slug, f"{slug}.ipynb", "notebook", gpu=True,
                           dataset_sources=[a.code_dataset, *[x for x in ds if x != a.code_dataset]], kernel_sources=ks)
    folder = write_kernel(slug, {f"{slug}.ipynb": json.dumps(nb, indent=1) + "\n"}, meta)
    print("parameters:")
    for k, v in params.items():
        print(f"  {k} = {v!r}")
    print(f"kernel folder: {folder}")
    if a.dry_run:
        print("\ncommands the stage cell would run (no files here: the wise stage shows its run.json check; satellite "
              "stages list every job as if each succeeds):")
        preview_commands(nb)
        print("\ndry run: nothing pushed")
        return
    if a.resume_from and not a.allow_incomplete_resume:
        check_resume_complete([r for r in ks if r == a.resume_from])
    push_kernel(folder)
    print("kernel:", kernel_url(kernel_ref(slug)))


# ------------------------------------------------------------------------------- push-code
def build_code_upload(folder, rev="HEAD"):
    """folder <- code.zip (git archive of rev) + dataset-metadata.json; returns the commit sha."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", ROOT, "rev-parse", rev], capture_output=True, text=True,
                         check=True).stdout.strip()
    subprocess.run(["git", "-C", ROOT, "archive", "--format=zip", "-o", folder / "code.zip", sha], check=True)
    names = zipfile.ZipFile(folder / "code.zip").namelist()
    if sum(n.endswith("rft/__init__.py") for n in names) != 1:
        raise SystemExit("code.zip must hold exactly one rft/__init__.py")
    (folder / "dataset-metadata.json").write_text(json.dumps(
        dict(id=CODE_DATASET, title=CODE_DATASET.split("/")[1], licenses=[dict(name="unknown")])) + "\n")
    return sha


def dataset_files(ref):
    names, token = [], None
    while True:
        args = ["datasets", "files", ref, "--format", "json", "--page-size", "200"]
        if token:
            args += ["--page-token", token]
        out = kaggle(*args)
        start = out.index("[")
        end = out.rindex("]") + 1
        names += [f["name"] for f in json.loads(out[start:end])]
        m = re.search(r"Next Page Token = (\S+)", out[end:]) or re.search(r"Next Page Token = (\S+)", out[:start])
        token = m.group(1) if m else None
        if not token:
            return names


def dataset_version(ref):
    s = json.loads(kaggle("datasets", "status", ref, "--format", "json"))
    return s["status"], s.get("current_version_number")


def cmd_push_code(a):
    global CODE_DATASET
    CODE_DATASET = a.code_dataset
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("note: uncommitted changes are NOT published (git archive of HEAD):\n" + dirty)
    _, before = dataset_version(CODE_DATASET)
    with tempfile.TemporaryDirectory() as tmp:
        sha = build_code_upload(tmp)
        print(f"publishing {sha[:10]} as a new version of {CODE_DATASET} (was v{before})")
        print(kaggle("datasets", "version", "-p", tmp, "-m", f"code @ {sha[:10]}").strip())
    t0 = time.time()
    while True:
        st, ver = dataset_version(CODE_DATASET)
        if st == "ready" and ver and before is not None and ver > before:
            break
        if time.time() - t0 > a.timeout * 60:
            raise SystemExit(f"{CODE_DATASET} not ready after {a.timeout} min (status {st}, v{ver})")
        time.sleep(10)
    for _ in range(30):   # the file listing can lag the version
        names = dataset_files(CODE_DATASET)
        inits = [n for n in names if n.endswith("rft/__init__.py")]
        if names and "code.zip" not in names:
            break
        time.sleep(10)
    print(f"{CODE_DATASET} v{ver} ready: {len(names)} files, rft/__init__.py at {inits}")
    if len(inits) != 1:
        raise SystemExit(f"expected exactly one rft/__init__.py, found {inits}")


# ------------------------------------------------------------------------------- status / download
def cmd_status(a):
    ref = kernel_ref(a.slug)
    print(f"{ref}: {kernel_status(ref)}  {kernel_url(ref)}")


def cmd_download(a):
    ref = kernel_ref(a.slug)
    dest = RUNS_DIR / a.name
    download_output(ref, dest, pattern=None if a.all else (a.pattern or KEEP_PATTERN))
    print(f"log: {dest / (ref.split('/')[1] + '.log')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("push-code", help="publish git HEAD as a new version of the code dataset")
    p.add_argument("--timeout", type=float, default=20, help="minutes to wait for the new version")
    p.add_argument("--code-dataset", default=CODE_DATASET, help="owner/slug of an existing code dataset you can write")
    p.set_defaults(fn=cmd_push_code)

    p = sp.add_parser("fetch", help="copy a notebook's output (minus checkpoints/data) to kaggle_runs/<name>")
    p.add_argument("--from", dest="src", required=True, help="owner/slug of an API-made kernel or a dataset")
    p.add_argument("--name", required=True, help="local name: kaggle_runs/<name>/")
    p.add_argument("--poll", type=float, default=15)
    p.set_defaults(fn=cmd_fetch)

    p = sp.add_parser("launch", help="push a GPU T4 x2 kernel running notebooks/kaggle.ipynb's stages")
    p.add_argument("--name", required=True, help=f"kernel slug, starting with {SLUG_PREFIX!r}")
    p.add_argument("--stages", nargs="+", required=True, choices=STAGE_CHOICES)
    p.add_argument("--resume-from", help="owner/slug of an API-made kernel (its latest output, which must be "
                   "COMPLETE) or a dataset, attached and resumed")
    p.add_argument("--allow-incomplete-resume", action="store_true", help="resume from a kernel that is not COMPLETE")
    p.add_argument("--data", help="owner/slug holding the compact data (e.g. the kernel that built it), attached "
                   "read-only (required for satellite stages); without it (and without data in --resume-from) the "
                   "notebook builds the data")
    p.add_argument("--code-dataset", default=CODE_DATASET,
                   help=f"owner/slug of the code dataset to attach (default {CODE_DATASET}; a teammate passes his own)")
    p.add_argument("--sat-robust", choices=["lpft", "wise"],
                   help="satB/satC: DINOv3-sat's id_val-selected robust variant, run for seeds 1-2 next to FT")
    p.add_argument("--africa-backbone", choices=list(SAT_KEYS),
                   help="satC: backbone of the Africa region x class reweighted FT")
    p.add_argument("--clip-full", nargs="+", help="satB/satC: CLIP keys that ALSO get FT/ft_zs/LP-FT/WiSE/wise_zs "
                   "(clip_vitl14 always does), e.g. remoteclip_vitl14")
    p.add_argument("--backbone", default="dinov2_vitb14", choices=["dinov2_vitb14", "clip_vitb16"])
    p.add_argument("--train-subset", default="40000", help="N, or none for full train")
    p.add_argument("--best-lr", help="seeds stage (and --wise-seeds): e.g. ft=3e-5,lpft=1e-5")
    p.add_argument("--seeds", type=int, nargs="+", help="seeds stage seeds (notebook default: 1 2)")
    p.add_argument("--grid-index", type=int, nargs="+", help="ft/lpft stages: lr grid indices (default 0 1 2)")
    p.add_argument("--wise-runs", nargs="+", help="LP-FT run names, one WiSE run each")
    p.add_argument("--wise-seeds", type=int, nargs="+", help="LP-FT seeds at --best-lr lpft=..., one WiSE run each")
    p.add_argument("--max-hours", type=float, help=f"commit budget (default 11; {SAT_MAX_HOURS} with satellite stages)")
    p.add_argument("--extra", default="", help="extra finetune flags")
    p.add_argument("--dry-run", action="store_true", help="write the kernel folder and preview; do not push")
    p.set_defaults(fn=cmd_launch)

    p = sp.add_parser("status", help="a kernel's status")
    p.add_argument("slug")
    p.set_defaults(fn=cmd_status)

    p = sp.add_parser("download", help="a kernel's output to kaggle_runs/<name>, without checkpoints/data")
    p.add_argument("slug")
    p.add_argument("--name", required=True)
    p.add_argument("--all", action="store_true", help="everything, checkpoints and data included")
    p.add_argument("--pattern", help="regex on output paths (overrides the default exclusions)")
    p.set_defaults(fn=cmd_download)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
