#!/usr/bin/env bash
# Used by the GitHub Actions workflows: commit what the run changed as github-actions[bot] and push to main.
#   bash scripts/ci_commit.sh "Auto-refresh results, score, rebuild site"
# Only the data, record and site folders are added. Anything else that changed (or live_late/) makes this fail
# instead of being committed. Never forces a push.
set -euo pipefail
cd "$(dirname "$0")/.."
msg="$1"; [ "${CI_COMMIT_EXACT:-0}" = "1" ] || msg="$1 ($(date -u +%F))"   # CI_COMMIT_EXACT=1 uses the message as given

git add data/raw data/live live backtest reports docs
leftover=$(git status --porcelain | grep -v '^[MADR]  ' || true)
if [ -n "$leftover" ]; then
  echo "Unexpected changes outside the allowed folders; refusing to commit:"; echo "$leftover"; exit 1
fi
if git diff --cached --quiet; then
  echo "Nothing changed; nothing to commit."; exit 0
fi
git diff --cached --stat
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -q -m "$msg"
git push origin HEAD:main
