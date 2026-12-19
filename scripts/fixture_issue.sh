#!/usr/bin/env bash
# Keep one GitHub issue titled "Fixture check needed" in step with the latest fixture check.
#   GH_TOKEN=... bash scripts/fixture_issue.sh path/to/issue_body.md
# Body file present  -> open the issue, or (if its text changed) update it and add a comment, which emails the owner.
# Body file absent   -> the sources agree: close the issue if it is open.
set -euo pipefail
title="Fixture check needed"
body="$1"
num=$(gh issue list --state open --limit 100 --json number,title | python3 -c "
import json,sys
print(next((i['number'] for i in json.load(sys.stdin) if i['title']=='$title'), ''))")
if [ -f "$body" ]; then
  if [ -z "$num" ]; then
    gh issue create --title "$title" --body-file "$body"
  else
    old=$(gh issue view "$num" --json body -q .body | tr -d '\r'); new=$(tr -d '\r' < "$body")
    if [ "$old" != "$new" ]; then
      gh issue edit "$num" --body-file "$body"
      gh issue comment "$num" --body "The fixture check now reports a different set of problems; the description above is updated."
    else
      echo "Issue #$num is already up to date."
    fi
  fi
elif [ -n "$num" ]; then
  gh issue close "$num" --comment "The two sources agree again, so closing this."
else
  echo "No problems and no open issue."
fi
