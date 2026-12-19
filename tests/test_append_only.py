"""src/append_only.py: the guard that stops a run from committing edited or removed frozen records."""

import subprocess

import pytest

from src import append_only as AO


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "live").mkdir()
    (tmp_path / "live_late").mkdir()
    (tmp_path / "live/predictions_log.csv").write_text("a,b\n1,2\n3,4\n")
    (tmp_path / "live/explanations.jsonl").write_text('{"x":1}\n')
    (tmp_path / "live_late/predictions_late.csv").write_text("a,b\n9,9\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "start")
    return tmp_path


def test_unchanged_and_appended_lines_pass(repo):
    assert AO.check(repo) == []
    with open(repo / "live/predictions_log.csv", "a") as fh:
        fh.write("5,6\n")
    with open(repo / "live/explanations.jsonl", "a") as fh:
        fh.write('{"x":2}\n')
    assert AO.check(repo) == []


@pytest.mark.parametrize("text", ["a,b\n1,2\n", "a,b\n1,2\n3,5\n", "a,b\n1,3\n3,4\n5,6\n", ""])
def test_removed_or_edited_rows_fail(repo, text):
    (repo / "live/predictions_log.csv").write_text(text)
    assert any("predictions_log.csv" in p for p in AO.check(repo))


def test_extending_the_last_line_fails(repo):
    (repo / "live/explanations.jsonl").write_text('{"x":1}\n{"x":2}')  # fine: new line, but...
    assert AO.check(repo) == []
    _git(repo, "commit", "-q", "-am", "unterminated")
    (repo / "live/explanations.jsonl").write_text('{"x":1}\n{"x":2},{"y":3}\n')
    assert any("extended" in p for p in AO.check(repo))


def test_deleted_frozen_file_fails(repo):
    (repo / "live/explanations.jsonl").unlink()
    assert any("deleted" in p for p in AO.check(repo))


def test_live_late_must_not_change(repo):
    (repo / "live_late/predictions_late.csv").write_text("a,b\n9,9\n8,8\n")
    assert any("predictions_late.csv" in p for p in AO.check(repo))
    _git(repo, "checkout", "--", "live_late")
    (repo / "live_late/new.csv").write_text("x\n")
    assert any("new.csv" in p for p in AO.check(repo))


def test_a_frozen_file_not_yet_committed_is_allowed(tmp_path):
    (tmp_path / "x").write_text("1")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "start")
    (tmp_path / "live").mkdir()
    (tmp_path / "live/predictions_log.csv").write_text("a\n")
    assert AO.check(tmp_path) == []
