"""scripts/refresh.sh must exit non-zero (and say which step) when any step fails. No network: a fake curl and a fake python3."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = "Div,Date,Time,HomeTeam,AwayTeam\n"


def _exe(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _sandbox(tmp_path, fail_module):
    """A tiny fake repo: old results (2 lines) vs 'published' results (4 lines), plus fake curl and python3."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/refresh.sh", tmp_path / "scripts/refresh.sh")
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/live").mkdir(parents=True)
    (tmp_path / "data/raw/E0_2627.csv").write_text(HEADER + "E0,01/01/2027,15:00,A,B\n")
    (tmp_path / "data/live/fixtures.csv").write_text("old\n")
    new = tmp_path / "published"
    new.mkdir()
    (new / "E0.csv").write_text(HEADER + "E0,01/01/2027,15:00,A,B\nE0,02/01/2027,15:00,C,D\nE0,03/01/2027,15:00,E,F\n")
    (new / "fixtures.csv").write_text("new\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    # fake curl: copy the right published file to the -o target
    _exe(bin_ / "curl", '#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out=$2; url=$1; shift; done\n'
         f'case "$url" in *fixtures.csv) cp {new}/fixtures.csv "$out";; *) cp {new}/E0.csv "$out";; esac\n')
    # fake python3: succeed quietly, except for the module named in fail_module
    _exe(bin_ / "python3", f'#!/bin/bash\n[ "$*" = "-m {fail_module}" ] || [[ "$*" == "-m {fail_module} "* ]] && {{ echo "boom (simulated)"; exit 1; }}\nexit 0\n')
    return bin_


def _run(tmp_path, bin_):
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "REFRESH_CURL": str(bin_ / "curl"), "REFRESH_NO_PIN": "1"}
    return subprocess.run(["bash", "scripts/refresh.sh"], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_all_steps_pass_exits_zero(tmp_path):
    r = _run(tmp_path, _sandbox(tmp_path, "nothing.fails"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Done." in r.stdout
    assert (tmp_path / "data/raw/E0_2627.csv").read_text().count("\n") == 4  # new results were copied in


def test_failing_step_exits_nonzero_and_names_the_step(tmp_path):
    for module, label in [("src.data", "src.data"), ("src.live", "src.live score"), ("src.backtest_weeks", "src.backtest_weeks"),
                          ("src.site", "src.site"), ("src.add_shots", "src.add_shots")]:
        sub = tmp_path / module
        sub.mkdir()
        r = _run(sub, _sandbox(sub, module))
        assert r.returncode != 0, f"{module}: {r.stdout}"
        assert f"Refresh FAILED at: {label}" in r.stdout
        assert "Done." not in r.stdout


def test_a_failing_step_in_the_middle_of_a_pipe_is_not_hidden(tmp_path):
    """add_shots and backtest_weeks used to be piped into tail/head, which hid their failures."""
    r = _run(tmp_path, _sandbox(tmp_path, "src.backtest_weeks"))
    assert r.returncode == 1


def test_download_failure_exits_nonzero(tmp_path):
    bin_ = _sandbox(tmp_path, "nothing.fails")
    _exe(bin_ / "curl", "#!/bin/bash\necho 'curl: (6) Could not resolve host' >&2\nexit 6\n")
    r = _run(tmp_path, bin_)
    assert r.returncode == 1 and "Download failed" in r.stdout
