"""Cross-check upcoming Premier League fixtures against two independent sources, and pick what is safe to freeze.

    python -m src.fixture_check --out-dir data/live --issue-body issue_body.md --github-output "$GITHUB_OUTPUT"

Sources
  (a) football-data.co.uk  fixtures.csv  (E0 rows; times are UK local time)
  (b) the official Premier League fixtures API behind fantasy.premierleague.com
      (public, no login; kickoff times are UTC; also gives the round number, "event")

A match is *agreed* only if both sources list it (same home team, same away team, same UK date) and the kickoff times
are within 30 minutes. Everything else is a problem and is reported, never guessed. An agreed match is *selected for
freezing* only if it has not kicked off, is not already in live/predictions_log.csv, and its round is ready: the
previous round's results are in, or it kicks off within 48 hours (so that no match is ever missed).

Team names are mapped to the names in data/processed/matches.csv. A name that does not map is an error (exit 2), not
a guess. A failed download is also an error, so the workflow fails and GitHub emails the owner.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

UK = ZoneInfo("Europe/London")
UTC = ZoneInfo("UTC")
TOLERANCE = timedelta(minutes=30)
HORIZON_DAYS = 14
READY_DEADLINE = timedelta(hours=48)   # freeze regardless once kickoff is this close
URGENT = timedelta(hours=72)           # a match this close that is not agreed is worth an email
POSTPONED_AFTER = timedelta(hours=72)  # an unplayed earlier-round match this old no longer blocks the round
SEASON_START = pd.Timestamp("2026-07-01")
TITLE = "Fixture check needed"

FD_URL = "https://football-data.co.uk/fixtures.csv"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
FPL_TEAMS_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"

# Names that differ from the ones in matches.csv. Only verified differences go here; anything else must match exactly.
ALIASES = {
    "football-data": {},
    "premier-league": {
        "Coventry City": "Coventry",
        "Hull City": "Hull",
        "Ipswich Town": "Ipswich",
        "Man Utd": "Man United",
        "Spurs": "Tottenham",
    },
}


class UnknownTeam(ValueError):
    """A team name from a source that does not map to a name in matches.csv."""


class FetchError(RuntimeError):
    """A download failed."""


def normalise(name, source, known):
    """Map a source's team name to the matches.csv name, or raise UnknownTeam. Never guesses."""
    n = str(name).strip()
    if n in known:
        return n
    mapped = ALIASES.get(source, {}).get(n)
    if mapped is None:
        raise UnknownTeam(f"{source}: team name {n!r} does not map to any name in matches.csv")
    if mapped not in known:
        raise UnknownTeam(f"{source}: alias {n!r} -> {mapped!r} is not a name in matches.csv")
    return mapped


def uk_now():
    return datetime.now(UK).replace(tzinfo=None)


def _utc_to_uk(ts):
    """'2026-12-26T12:30:00Z' -> naive UK local datetime (NaT if missing)."""
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return pd.NaT
    t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return pd.Timestamp(t.astimezone(UK).replace(tzinfo=None))


def _window(df, now, horizon_days):
    """Keep matches that have not started and whose UK date is within [today, today + horizon]."""
    today = pd.Timestamp(now.date())
    in_window = (df["date"] >= today) & (df["date"] <= today + pd.Timedelta(days=horizon_days))
    started = df["kickoff"].notna() & (df["kickoff"] <= pd.Timestamp(now))
    return df[in_window & ~started].reset_index(drop=True)


def _unique(df, source):
    dup = df[df.duplicated(["home", "away"], keep=False)]
    if len(dup):
        raise ValueError(f"{source}: the same fixture appears more than once in the window: "
                         + ", ".join(sorted({f'{h} v {a}' for h, a in zip(dup.home, dup.away)})))
    return df


def parse_football_data(path_or_text, known, now, horizon_days=HORIZON_DAYS):
    """E0 rows of football-data's fixtures.csv -> DataFrame[home, away, date, kickoff] (kickoff: UK local, may be NaT)."""
    import io
    src = io.StringIO(path_or_text) if "\n" in str(path_or_text) else path_or_text
    fx = pd.read_csv(src, encoding="utf-8-sig")
    fx = fx[fx["Div"] == "E0"].dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    date = pd.to_datetime(fx["Date"], dayfirst=True)
    time_ = fx["Time"].astype(str) if "Time" in fx.columns else pd.Series("", index=fx.index)
    kickoff = pd.to_datetime(date.dt.strftime("%Y-%m-%d") + " " + time_, errors="coerce")
    out = pd.DataFrame({
        "home": [normalise(x, "football-data", known) for x in fx["HomeTeam"]],
        "away": [normalise(x, "football-data", known) for x in fx["AwayTeam"]],
        "date": date.dt.normalize().values, "kickoff": kickoff.values})
    return _unique(_window(out, now, horizon_days), "football-data")


def parse_premier_league(fixtures, teams, known, now, horizon_days=HORIZON_DAYS):
    """FPL fixtures + bootstrap-static JSON -> DataFrame[home, away, date, kickoff, event] (kickoff: UK local)."""
    names = {t["id"]: normalise(t["name"], "premier-league", known) for t in teams}
    rows = []
    for f in fixtures:
        ko = _utc_to_uk(f.get("kickoff_time"))
        rows.append({"home": names[f["team_h"]], "away": names[f["team_a"]], "kickoff": ko,
                     "date": ko.normalize() if pd.notna(ko) else pd.NaT, "event": f.get("event")})
    df = pd.DataFrame(rows, columns=["home", "away", "date", "kickoff", "event"])
    return df


def premier_league_window(df, now, horizon_days=HORIZON_DAYS):
    return _unique(_window(df.dropna(subset=["date"]), now, horizon_days), "premier-league")


def compare(fd, pl):
    """Return (agreed, problems). agreed: DataFrame[home, away, date, kickoff(earliest), event]; problems: list of dicts."""
    a = {(r.home, r.away): r for r in fd.itertuples()}
    b = {(r.home, r.away): r for r in pl.itertuples()}
    agreed, problems = [], []
    fmt = lambda t: "no time" if pd.isna(t) else pd.Timestamp(t).strftime("%a %d %b %H:%M")
    for key in sorted(set(a) | set(b)):
        home, away = key
        x, y = a.get(key), b.get(key)
        base = {"home": home, "away": away}
        if x is None or y is None:
            when = (y if x is None else x).kickoff
            problems.append({**base, "kind": "missing", "kickoff": when,
                             "detail": f"only listed by {'the Premier League API' if x is None else 'football-data.co.uk'} "
                                       f"({fmt(when)}); not listed by {'football-data.co.uk' if x is None else 'the Premier League API'}"})
            continue
        if pd.Timestamp(x.date) != pd.Timestamp(y.date):
            problems.append({**base, "kind": "disagree", "kickoff": min(t for t in (x.kickoff, y.kickoff) if pd.notna(t)) if pd.notna(x.kickoff) or pd.notna(y.kickoff) else pd.NaT,
                             "detail": f"dates differ: football-data {fmt(x.kickoff)} vs Premier League {fmt(y.kickoff)}"})
        elif pd.isna(x.kickoff) or pd.isna(y.kickoff):
            problems.append({**base, "kind": "disagree", "kickoff": x.kickoff if pd.notna(x.kickoff) else y.kickoff,
                             "detail": f"a kickoff time is missing: football-data {fmt(x.kickoff)}, Premier League {fmt(y.kickoff)}"})
        elif abs(pd.Timestamp(x.kickoff) - pd.Timestamp(y.kickoff)) > TOLERANCE:
            gap = int(abs(pd.Timestamp(x.kickoff) - pd.Timestamp(y.kickoff)).total_seconds() // 60)
            problems.append({**base, "kind": "disagree", "kickoff": min(x.kickoff, y.kickoff),
                             "detail": f"kickoff times differ by {gap} minutes: football-data {fmt(x.kickoff)} vs Premier League {fmt(y.kickoff)}"})
        else:
            agreed.append({**base, "date": pd.Timestamp(min(x.kickoff, y.kickoff)).normalize(),
                           "kickoff": min(pd.Timestamp(x.kickoff), pd.Timestamp(y.kickoff)), "event": y.event})
    return pd.DataFrame(agreed, columns=["home", "away", "date", "kickoff", "event"]), problems


def played_pairs(matches_path):
    """(home, away) pairs already played this season, from matches.csv."""
    m = pd.read_csv(matches_path, parse_dates=["Date"])
    m = m[m["Date"] >= SEASON_START]
    return set(zip(m["HomeTeam"], m["AwayTeam"]))


def frozen_pairs(log_path):
    """(home, away) -> match_date already in the frozen log (this season has each pair once)."""
    p = Path(log_path)
    if not p.exists():
        return {}
    log = pd.read_csv(p)
    return {(h, a): str(d) for h, a, d in zip(log["home"], log["away"], log["match_date"])}


def round_ready(event, pl_all, played, now):
    """Is the previous round finished (results in)? Returns (ready, reason)."""
    if event is None or pd.isna(event):
        return False, "no round number from the Premier League API"
    prev = pl_all[pl_all["event"] < event]["event"]
    if prev.empty:
        return True, "first round of the season"
    prev_event = prev.max()
    blocking = []
    for r in pl_all[pl_all["event"] == prev_event].itertuples():
        if (r.home, r.away) in played:
            continue
        if pd.notna(r.kickoff) and pd.Timestamp(r.kickoff) < pd.Timestamp(now) - POSTPONED_AFTER:
            continue  # long overdue and still unplayed: postponed, must not block the next round forever
        blocking.append(f"{r.home} v {r.away}")
    if blocking:
        return False, f"waiting for Matchweek {int(prev_event)} results ({len(blocking)} missing)"
    return True, f"Matchweek {int(prev_event)} results are in"


def select_to_freeze(agreed, pl_all, played, frozen, now):
    """Pick agreed matches that may be frozen now. Returns (selected DataFrame, notes list)."""
    keep, notes = [], []
    for r in agreed.itertuples():
        label = f"{r.home} v {r.away} ({pd.Timestamp(r.kickoff):%a %d %b %H:%M})"
        if (r.home, r.away) in frozen:
            continue
        if pd.Timestamp(r.kickoff) <= pd.Timestamp(now):
            notes.append(f"skip {label}: already started")
            continue
        ready, why = round_ready(r.event, pl_all, played, now)
        soon = pd.Timestamp(r.kickoff) - pd.Timestamp(now) <= READY_DEADLINE
        if ready or soon:
            keep.append(r._asdict())
            notes.append(f"freeze {label}: {why}" + ("" if ready else "; kicks off within 48 hours, so freezing now"))
        else:
            notes.append(f"wait {label}: {why}")
    sel = pd.DataFrame(keep).drop(columns="Index", errors="ignore") if keep else agreed.iloc[0:0]
    return sel.reset_index(drop=True), notes


def moved_after_freeze(agreed, frozen):
    """Frozen matches whose agreed date is now different (rescheduled): worth a look."""
    out = []
    for r in agreed.itertuples():
        old = frozen.get((r.home, r.away))
        if old and old != pd.Timestamp(r.date).strftime("%Y-%m-%d"):
            out.append({"home": r.home, "away": r.away, "kind": "moved", "kickoff": r.kickoff,
                        "detail": f"already frozen for {old} but both sources now say {pd.Timestamp(r.date):%Y-%m-%d}"})
    return out


def fixtures_file_frame(selected):
    """The fixtures file `python -m src.live predict` reads: Date, Time (UK local), HomeTeam, AwayTeam."""
    s = selected.sort_values("kickoff")
    return pd.DataFrame({"Date": s["kickoff"].dt.strftime("%d/%m/%Y"), "Time": s["kickoff"].dt.strftime("%H:%M"),
                         "HomeTeam": s["home"], "AwayTeam": s["away"]})


def date_label(dates):
    """'19-21 Dec', '19 Dec', '29 Dec-1 Jan'."""
    d = sorted(pd.to_datetime(list(dates)))
    a, b = d[0], d[-1]
    if a == b:
        return f"{a.day} {a:%b}"
    if (a.month, a.year) == (b.month, b.year):
        return f"{a.day}-{b.day} {a:%b}"
    return f"{a.day} {a:%b}-{b.day} {b:%b}"


def issue_body(problems, owner="Dhruv1956"):
    lines = [f"@{owner} the automatic fixture check found matches it will **not** freeze, because the two sources "
             "(football-data.co.uk and the official Premier League API) do not agree. Nothing was guessed.", ""]
    kinds = [("disagree", "The sources disagree"), ("moved", "Rescheduled after freezing"),
             ("missing", "Listed by only one source")]
    for kind, title in kinds:
        rows = [p for p in problems if p["kind"] == kind]
        if rows:
            lines += [f"### {title}", ""] + [f"- **{p['home']} v {p['away']}**: {p['detail']}" for p in rows] + [""]
    lines += ["_This issue updates itself and closes when the sources agree. Matches listed by only one source are reported "
              "here only once they kick off within 72 hours. If a fixture is right, wait for the source to catch up; to freeze "
              "by hand, push a `data/live/fixtures_mw*.csv`._"]
    return "\n".join(lines) + "\n"


def actionable(problems, now):
    """Problems worth an email: any real disagreement or reschedule, or a missing match that kicks off within 72 hours.
    A match listed by only one source far ahead is usually just not published yet (football-data lists one round)."""
    out = []
    for p in problems:
        if p["kind"] in ("disagree", "moved"):
            out.append(p)
        elif pd.isna(p["kickoff"]) or pd.Timestamp(p["kickoff"]) - pd.Timestamp(now) <= URGENT:
            out.append(p)
    return out


def fetch(url, tries=3, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; epl-predictor fixture check)"})
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8-sig")
        except Exception as e:  # noqa: BLE001 - any failure is a failed fetch
            err = e
            time.sleep(2 * (i + 1))
    raise FetchError(f"could not download {url}: {err}")


def run(args):
    now = pd.Timestamp(args.now).to_pydatetime() if args.now else uk_now()
    known = set(pd.read_csv(args.matches, usecols=["HomeTeam", "AwayTeam"]).stack())
    fd = parse_football_data(Path(args.fd).read_text(encoding="utf-8-sig"), known, now, args.horizon_days)
    fixtures = json.loads(Path(args.pl_fixtures).read_text() if args.pl_fixtures else fetch(FPL_FIXTURES_URL))
    teams = json.loads(Path(args.pl_teams).read_text())["teams"] if args.pl_teams else json.loads(fetch(FPL_TEAMS_URL))["teams"]
    pl_all = parse_premier_league(fixtures, teams, known, now)
    pl = premier_league_window(pl_all, now, args.horizon_days)
    agreed, problems = compare(fd, pl)
    frozen = frozen_pairs(args.log)
    problems += moved_after_freeze(agreed, frozen)
    selected, notes = select_to_freeze(agreed, pl_all, played_pairs(args.matches), frozen, now)

    print(f"football-data: {len(fd)} upcoming E0 matches | Premier League API: {len(pl)} | agreed: {len(agreed)} | problems: {len(problems)}")
    for n in notes:
        print("  " + n)
    for p in problems:
        print(f"  PROBLEM [{p['kind']}] {p['home']} v {p['away']}: {p['detail']}")

    loud = actionable(problems, now)
    body = Path(args.issue_body) if args.issue_body else None
    if body:
        body.unlink(missing_ok=True)
        if loud:
            body.write_text(issue_body(loud))
    out_file, n, label = "", len(selected), ""
    if n:
        label = date_label(selected["date"])
        name = f"fixtures_auto_{now:%Y-%m-%d}.csv"
        if (Path(args.out_dir) / name).exists():
            name = f"fixtures_auto_{now:%Y-%m-%d}_{now:%H%M}.csv"
        out_file = str(Path(args.out_dir) / name)
        if not args.dry_run:
            fixtures_file_frame(selected).to_csv(out_file, index=False)
            print(f"Wrote {out_file}")
    if args.github_output:
        with open(args.github_output, "a") as fh:
            fh.write(f"n_freeze={0 if args.dry_run else n}\nlabel={label}\nfile={'' if args.dry_run else out_file}\n"
                     f"issue={'yes' if loud else 'no'}\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/processed/matches.csv")
    ap.add_argument("--fd", default="data/live/fixtures.csv", help="football-data fixtures.csv (downloaded by scripts/refresh.sh)")
    ap.add_argument("--log", default="live/predictions_log.csv")
    ap.add_argument("--out-dir", default="data/live")
    ap.add_argument("--issue-body", default=None, help="write the issue text here when there is something to report")
    ap.add_argument("--github-output", default=None)
    ap.add_argument("--horizon-days", type=int, default=HORIZON_DAYS)
    ap.add_argument("--now", default=None, help="UK local time, for dry runs and tests")
    ap.add_argument("--pl-fixtures", default=None, help="saved Premier League fixtures JSON (instead of downloading)")
    ap.add_argument("--pl-teams", default=None, help="saved bootstrap-static JSON (instead of downloading)")
    ap.add_argument("--dry-run", action="store_true", help="print only; write no fixtures file")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except (FetchError, UnknownTeam, ValueError, KeyError) as e:
        print(f"FIXTURE CHECK ERROR ({type(e).__name__}): {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
