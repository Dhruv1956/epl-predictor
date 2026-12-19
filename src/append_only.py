"""Check that the frozen records only grew, before anything is committed.

    python -m src.append_only            # compare the working tree with HEAD

live/predictions_log.csv and live/explanations.jsonl may only gain whole lines at the end: the old bytes must be an
exact prefix of the new file. live_late/ (predictions made after kickoff) must not change at all. Exit status 1 and a
list of problems if either rule is broken, so a script or a workflow can refuse to commit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FROZEN = ["live/predictions_log.csv", "live/explanations.jsonl"]
UNCHANGED_DIRS = ["live_late"]


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True)


def check(root=".", ref="HEAD"):
    """Return a list of problems (empty means the append-only rules hold)."""
    root = Path(root)
    problems = []
    for rel in FROZEN:
        old = _git(root, "show", f"{ref}:{rel}")
        if old.returncode != 0:
            continue  # not in the last commit yet: nothing to protect
        f = root / rel
        if not f.exists():
            problems.append(f"{rel} was deleted")
            continue
        old, new = old.stdout, f.read_bytes()
        if not new.startswith(old):
            problems.append(f"{rel}: existing content was changed or removed")
        elif len(new) > len(old) and old and not old.endswith(b"\n"):
            problems.append(f"{rel}: the last existing line was extended instead of a new line being added")
    for d in UNCHANGED_DIRS:
        changed = _git(root, "diff", "--name-only", ref, "--", d).stdout.decode().split()
        new = _git(root, "ls-files", "--others", "--exclude-standard", "--", d).stdout.decode().split()
        problems += [f"{p}: must not change" for p in changed + new]
    return problems


def main():
    problems = check()
    if problems:
        print("APPEND-ONLY CHECK FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("Append-only check passed: live/ files only gained lines and live_late/ is unchanged.")


if __name__ == "__main__":
    main()
