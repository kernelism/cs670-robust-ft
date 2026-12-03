"""rft.sweep running jobs: one shared deadline, deferral, per-job summary, nonzero exit on failure.
finetune is replaced by a fake script that records its argv and acts on its run's lr."""
import json
import sys
import time
import types

import pytest
import yaml

import rft.sweep as sweep

FAKE = r'''
import json, os, pathlib, sys
argv = sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
run, lr = opt("--run"), opt("--lr")
with open(os.environ["FAKE_RECORD"], "a") as f:
    f.write(json.dumps(argv) + "\n")
act = json.loads(os.environ.get("FAKE_ACT", "{}")).get(lr, "done")
print(f"fake training {run}")
if act == "fail":
    print("Traceback: CUDA out of memory (fake)")
    sys.exit(3)
d = pathlib.Path(opt("--out_dir", "outputs")) / run
d.mkdir(parents=True, exist_ok=True)
status, reason = ("incomplete", "deadline") if act == "deadline" else ("done", None)
(d / "run.json").write_text(json.dumps(dict(status=status, stop_reason=reason)))
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = tmp_path / "fake_finetune.py"
    fake.write_text(FAKE)
    rec = tmp_path / "record.jsonl"
    monkeypatch.setattr(sweep, "FINETUNE_CMD", [sys.executable, str(fake)])
    monkeypatch.setattr(sweep, "POLL_SECONDS", 0.05)
    monkeypatch.setenv("FAKE_RECORD", str(rec))
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(dict(backbone="test_vit", grids=dict(ft=dict(lr=[1e-5, 3e-5, 1e-4])))))

    def run(*args, act=None):
        if act:
            monkeypatch.setenv("FAKE_ACT", json.dumps(act))
        return sweep.main([str(cfg), "--method", "ft", "--all", *args, "--", "--out_dir", str(tmp_path / "out")])

    def recorded():
        return [json.loads(l) for l in rec.read_text().splitlines()] if rec.exists() else []

    return types.SimpleNamespace(run=run, recorded=recorded, tmp=tmp_path)


MODES = [[], ["--gpus", "0,1"]]


@pytest.mark.parametrize("mode", MODES, ids=["sequential", "gpus"])
def test_a_failed_job_makes_the_sweep_exit_nonzero_after_the_others_ran(env, mode, capsys):
    with pytest.raises(SystemExit) as e:
        env.run(*mode, act={"3e-05": "fail"})
    assert e.value.code not in (0, None)
    assert len(env.recorded()) == 3                      # the other jobs still ran
    out = capsys.readouterr().out
    summary = out[out.index("sweep summary"):]
    assert "ft_test_vit_lr3e-05_s0" in summary and "failed" in summary
    assert summary.count("done") == 2
    assert "sweep_ft_test_vit_lr3e-05_s0.log" in summary
    assert "CUDA out of memory (fake)" in summary         # tail of the failed job's log


@pytest.mark.parametrize("mode", MODES, ids=["sequential", "gpus"])
def test_all_ok_sweep_prints_a_table_and_returns(env, mode, capsys):
    res = env.run(*mode, act={"1e-05": "deadline"})
    assert {r["status"] for r in res} == {"done", "stopped-at-deadline"}
    out = capsys.readouterr().out
    summary = out[out.index("sweep summary"):]
    assert "stopped-at-deadline" in summary and "lr1e-05" in summary
    for r in res:
        assert r["log"] in summary


@pytest.mark.parametrize("mode", MODES, ids=["sequential", "gpus"])
def test_max_hours_becomes_one_deadline_shared_by_every_job(env, mode):
    t = time.time()
    env.run(*mode, "--max_hours", "2")
    argvs = env.recorded()
    assert len(argvs) == 3
    dls = {a[a.index("--deadline") + 1] for a in argvs}
    assert len(dls) == 1 and abs(float(dls.pop()) - (t + 7200)) < 60
    assert not any("--max_hours" in a for a in argvs)


def test_max_hours_passed_through_to_finetune_is_also_converted(env, tmp_path):
    cfg = env.tmp / "c.yaml"
    t = time.time()
    sweep.main([str(cfg), "--method", "ft", "--all", "--gpus", "0,1", "--",
                "--out_dir", str(tmp_path / "out"), "--max_hours", "1"])
    argvs = env.recorded()
    assert not any("--max_hours" in a for a in argvs)
    dls = {a[a.index("--deadline") + 1] for a in argvs}
    assert len(dls) == 1 and abs(float(dls.pop()) - (t + 3600)) < 60


@pytest.mark.parametrize("mode", MODES, ids=["sequential", "gpus"])
def test_jobs_with_under_ten_minutes_left_are_deferred_not_failed(env, mode, capsys):
    res = env.run(*mode, "--deadline", f"{time.time() + 300:.0f}")
    assert env.recorded() == []
    assert [r["status"] for r in res] == ["deferred"] * 3
    assert "deferred" in capsys.readouterr().out


def test_gpu_sweep_defers_the_job_that_would_start_too_late(env, monkeypatch, capsys):
    # two jobs start at once with 12 min left; each poll costs 5 min, so the third would start with < 10 min
    clock = [1_000_000.0]

    def sleep(s):
        time.sleep(s)
        clock[0] += 300

    monkeypatch.setattr(sweep, "time", types.SimpleNamespace(time=lambda: clock[0], sleep=sleep))
    res = env.run("--gpus", "0,1", "--deadline", f"{clock[0] + 720:.0f}")
    assert [r["status"] for r in res] == ["done", "done", "deferred"]
    assert len(env.recorded()) == 2
