"""The manual freeze path attaches odds when it can, and still freezes (warning only) when it cannot."""

import os
import stat
import subprocess
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src import live as L
from tests.test_live import league  # noqa: F401  (fixture: a synthetic league with upcoming fixtures)

WORKFLOW = Path(__file__).resolve().parent.parent / ".github/workflows/freeze.yml"


def _predict(tmp, odds_file):
    log = tmp / "log.csv"
    L.main(["predict", "--matches", str(tmp / "matches.csv"), "--fixtures", str(tmp / "fixtures.csv"), "--log", str(log),
            "--odds-from", str(odds_file), "--allow-past", "--no-explain"])
    return pd.read_csv(log)


@pytest.mark.parametrize("text", ["Div,Date,HomeTeam,AwayTeam,B365H,B365D,B365A\n",                     # no rows
                                  "Div,Date,HomeTeam,AwayTeam,B365H,B365D,B365A\nD1,01/01/2030,X,Y,2,3,4\n",  # no E0 rows
                                  "Div,Date,HomeTeam,AwayTeam\nE0,01/01/2030,X,Y\n"])                   # no odds columns
def test_no_matching_odds_still_freezes_with_a_warning(league, capsys, text):  # noqa: F811
    tmp, _, upcoming, _ = league
    (tmp / "odds.csv").write_text(text)
    log = _predict(tmp, tmp / "odds.csv")
    assert len(log) == len(upcoming) * len(L.MODELS) and log["bookH"].isna().all()
    assert "NO bookmaker odds" in capsys.readouterr().out


def test_matching_odds_are_attached(league):  # noqa: F811
    tmp, _, upcoming, _ = league
    r = upcoming.iloc[0]
    (tmp / "odds.csv").write_text("Div,Date,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
                                  f"E0,{r.Date:%d/%m/%Y},{r.HomeTeam},{r.AwayTeam},2.0,3.4,3.8\n")
    log = _predict(tmp, tmp / "odds.csv")
    got = log[(log.home == r.HomeTeam) & (log.away == r.AwayTeam)]
    assert (got["odds_H"] == 2.0).all() and got["bookH"].notna().all()


@pytest.mark.parametrize("present", [True, False])
def test_workflow_step_passes_odds_only_if_the_file_exists(tmp_path, present):
    lines = WORKFLOW.read_text().split("- name: Freeze predictions (append-only)")[1].split("\n      - name:")[0]
    script = textwrap.dedent(lines.split("run: |\n")[1])
    (tmp_path / "data/live").mkdir(parents=True)
    if present:
        (tmp_path / "data/live/fixtures.csv").write_text("Div\n")
    fake = tmp_path / "python"
    fake.write_text('#!/bin/bash\necho "$@" >> calls.txt\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FILES": "data/live/fixtures_mw99.csv"}
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True)
    call = (tmp_path / "calls.txt").read_text().strip()
    extra = " --odds-from data/live/fixtures.csv" if present else ""
    assert call == "-m src.live predict --fixtures data/live/fixtures_mw99.csv" + extra
