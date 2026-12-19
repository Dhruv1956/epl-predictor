"""src/fixture_check.py: team-name mapping, the two-source agreement rule, round readiness. Saved samples, no network."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import fixture_check as FC
from src import live

S = Path(__file__).parent / "samples"
KNOWN = {"Arsenal", "Aston Villa", "Coventry", "Man United", "Tottenham", "Hull", "Chelsea", "Ipswich", "Everton"}
NOW = pd.Timestamp("2026-12-22 10:00").to_pydatetime()


def load(now=NOW):
    fd = FC.parse_football_data((S / "fd_fixtures_sample.csv").read_text(encoding="utf-8-sig"), KNOWN, now)
    teams = json.loads((S / "pl_teams_sample.json").read_text())["teams"]
    pl_all = FC.parse_premier_league(json.loads((S / "pl_fixtures_sample.json").read_text()), teams, KNOWN, now)
    return fd, pl_all, FC.premier_league_window(pl_all, now)


# ---- name mapping ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [("Spurs", "Tottenham"), ("Man Utd", "Man United"), ("Hull City", "Hull"),
                                           ("Coventry City", "Coventry"), ("Ipswich Town", "Ipswich"), ("Arsenal", "Arsenal"),
                                           (" Chelsea ", "Chelsea")])
def test_names_map_to_matches_csv_names(name, expected):
    assert FC.normalise(name, "premier-league", KNOWN) == expected


@pytest.mark.parametrize("name", ["Tottenham Hotspur", "Man. Utd", "Arsenal FC", "", "Nottm Forest"])
def test_unknown_name_is_an_error_not_a_guess(name):
    with pytest.raises(FC.UnknownTeam):
        FC.normalise(name, "premier-league", KNOWN)


def test_an_alias_that_points_outside_matches_csv_is_an_error():
    with pytest.raises(FC.UnknownTeam):
        FC.normalise("Spurs", "premier-league", KNOWN - {"Tottenham"})


def test_every_alias_target_is_a_real_team():
    m = pd.read_csv(Path(__file__).parent.parent / "data/processed/matches.csv", usecols=["HomeTeam"]) if (Path(__file__).parent.parent / "data/processed/matches.csv").exists() else None
    if m is None:
        pytest.skip("matches.csv not built")
    known = set(m["HomeTeam"])
    for src, table in FC.ALIASES.items():
        for old, new in table.items():
            assert new in known, (src, old, new)


def test_unmapped_name_in_a_source_stops_the_run():
    teams = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Brand New FC"}]
    with pytest.raises(FC.UnknownTeam):
        FC.parse_premier_league([{"event": 1, "team_h": 1, "team_a": 2, "kickoff_time": "2026-12-26T12:30:00Z"}], teams, KNOWN, NOW)
    csv = "Div,Date,Time,HomeTeam,AwayTeam\nE0,26/12/2026,12:30,Arsenal,Brand New FC\n"
    with pytest.raises(FC.UnknownTeam):
        FC.parse_football_data(csv, KNOWN, NOW)


# ---- parsing ---------------------------------------------------------------------------------------------------

def test_only_e0_rows_inside_the_14_day_window_are_kept():
    fd, _, pl = load()
    assert "Antwerp" not in set(fd.home)                      # other league
    assert ("Arsenal", "Tottenham") not in set(zip(fd.home, fd.away))   # 20 Jan, beyond 14 days
    assert ("Arsenal", "Tottenham") not in set(zip(pl.home, pl.away))
    assert len(fd) == 5


def test_started_matches_are_dropped():
    fd, _, pl = load(pd.Timestamp("2026-12-26 12:31").to_pydatetime())
    assert ("Aston Villa", "Arsenal") not in set(zip(fd.home, fd.away))


def test_utc_is_converted_to_uk_time_in_summer_and_winter():
    assert FC._utc_to_uk("2026-12-26T12:30:00Z") == pd.Timestamp("2026-12-26 12:30")
    assert FC._utc_to_uk("2027-08-14T11:30:00Z") == pd.Timestamp("2027-08-14 12:30")   # BST
    assert pd.isna(FC._utc_to_uk(None))


def test_duplicate_fixture_in_one_source_is_an_error():
    csv = "Div,Date,Time,HomeTeam,AwayTeam\nE0,26/12/2026,12:30,Arsenal,Chelsea\nE0,27/12/2026,12:30,Arsenal,Chelsea\n"
    with pytest.raises(ValueError):
        FC.parse_football_data(csv, KNOWN, NOW)


# ---- the two-source agreement rule ----------------------------------------------------------------------------

def test_agreement_rule_on_the_sample():
    fd, _, pl = load()
    agreed, problems = FC.compare(fd, pl)
    assert set(zip(agreed.home, agreed.away)) == {("Aston Villa", "Arsenal"), ("Chelsea", "Hull")}
    by = {(p["home"], p["away"]): p for p in problems}
    assert by[("Tottenham", "Coventry")]["kind"] == "disagree" and "35 minutes" in by[("Tottenham", "Coventry")]["detail"]
    assert by[("Man United", "Ipswich")]["kind"] == "disagree" and "dates differ" in by[("Man United", "Ipswich")]["detail"]
    assert by[("Hull", "Aston Villa")]["kind"] == "missing" and "only listed by the Premier League API" in by[("Hull", "Aston Villa")]["detail"]
    assert by[("Ipswich", "Arsenal")]["kind"] == "missing" and "only listed by football-data" in by[("Ipswich", "Arsenal")]["detail"]
    assert len(problems) == 4


def test_agreed_kickoff_is_the_earliest_of_the_two():
    fd, _, pl = load()
    agreed, _ = FC.compare(fd, pl)
    row = agreed[agreed.home == "Chelsea"].iloc[0]     # football-data 15:20, Premier League 15:00
    assert row.kickoff == pd.Timestamp("2026-12-26 15:00")


@pytest.mark.parametrize("gap_min,ok", [(0, True), (29, True), (30, True), (31, False), (120, False)])
def test_thirty_minute_tolerance(gap_min, ok):
    a = pd.DataFrame({"home": ["Arsenal"], "away": ["Chelsea"], "date": [pd.Timestamp("2026-12-26")],
                      "kickoff": [pd.Timestamp("2026-12-26 12:30")]})
    b = a.assign(kickoff=pd.Timestamp("2026-12-26 12:30") + pd.Timedelta(minutes=gap_min), event=17)
    agreed, problems = FC.compare(a, b)
    assert (len(agreed) == 1) is ok and (len(problems) == 0) is ok


def test_a_missing_kickoff_time_is_not_agreement():
    a = pd.DataFrame({"home": ["Arsenal"], "away": ["Chelsea"], "date": [pd.Timestamp("2026-12-26")], "kickoff": [pd.NaT]})
    b = pd.DataFrame({"home": ["Arsenal"], "away": ["Chelsea"], "date": [pd.Timestamp("2026-12-26")],
                      "kickoff": [pd.Timestamp("2026-12-26 12:30")], "event": [17]})
    agreed, problems = FC.compare(a, b)
    assert agreed.empty and problems[0]["kind"] == "disagree"


def test_home_and_away_must_not_be_swapped():
    a = pd.DataFrame({"home": ["Arsenal"], "away": ["Chelsea"], "date": [pd.Timestamp("2026-12-26")], "kickoff": [pd.Timestamp("2026-12-26 12:30")]})
    b = pd.DataFrame({"home": ["Chelsea"], "away": ["Arsenal"], "date": [pd.Timestamp("2026-12-26")], "kickoff": [pd.Timestamp("2026-12-26 12:30")], "event": [17]})
    agreed, problems = FC.compare(a, b)
    assert agreed.empty and len(problems) == 2


# ---- what gets frozen -----------------------------------------------------------------------------------------

def _agreed_sample(now):
    fd, pl_all, pl = load(now)
    return FC.compare(fd, pl)[0], pl_all


def test_frozen_pairs_are_never_selected_again():
    agreed, pl_all = _agreed_sample(NOW)
    played = {("Arsenal", "Man United"), ("Chelsea", "Aston Villa")}
    sel, _ = FC.select_to_freeze(agreed, pl_all, played, {("Chelsea", "Hull"): "2026-12-26"}, NOW)
    assert set(sel.home) == {"Aston Villa"}


def test_round_waits_for_the_previous_rounds_results():
    agreed, pl_all = _agreed_sample(NOW)
    sel, notes = FC.select_to_freeze(agreed, pl_all, {("Arsenal", "Man United")}, {}, NOW)   # Chelsea v Aston Villa not in yet
    assert sel.empty and any("waiting for Matchweek 16" in n for n in notes)
    sel, _ = FC.select_to_freeze(agreed, pl_all, {("Arsenal", "Man United"), ("Chelsea", "Aston Villa")}, {}, NOW)
    assert len(sel) == 2


def test_a_match_kicking_off_within_48_hours_is_frozen_even_if_results_are_missing():
    now = pd.Timestamp("2026-12-24 13:00").to_pydatetime()    # Aston Villa v Arsenal is 47.5 hours away
    agreed, pl_all = _agreed_sample(now)
    sel, notes = FC.select_to_freeze(agreed, pl_all, set(), {}, now)
    assert set(sel.home) == {"Aston Villa"}                    # Chelsea v Hull is 50 hours away, so it still waits
    assert any("within 48 hours" in n for n in notes) and any(n.startswith("wait Chelsea v Hull") for n in notes)


def test_a_long_postponed_match_does_not_block_the_next_round():
    agreed, pl_all = _agreed_sample(NOW)
    pl_all = pl_all.copy()
    pl_all.loc[pl_all.home == "Chelsea", "kickoff"] = pd.Timestamp("2026-12-10 15:00")   # postponed, still unplayed
    sel, _ = FC.select_to_freeze(agreed, pl_all, {("Arsenal", "Man United")}, {}, NOW)
    assert len(sel) == 2


def test_a_started_match_is_never_selected():
    agreed, pl_all = _agreed_sample(NOW)
    late = pd.Timestamp("2026-12-26 13:00").to_pydatetime()
    sel, notes = FC.select_to_freeze(agreed, pl_all, set(), {}, late)
    assert "Aston Villa" not in set(sel.home) and any("already started" in n for n in notes)


def test_rescheduled_after_freeze_is_reported():
    agreed, _ = _agreed_sample(NOW)
    moved = FC.moved_after_freeze(agreed, {("Chelsea", "Hull"): "2026-12-20"})
    assert len(moved) == 1 and moved[0]["kind"] == "moved"
    assert FC.moved_after_freeze(agreed, {("Chelsea", "Hull"): "2026-12-26"}) == []


# ---- output files ---------------------------------------------------------------------------------------------

def test_fixtures_file_is_readable_by_predict_with_uk_times(tmp_path):
    agreed, _ = _agreed_sample(NOW)
    p = tmp_path / "f.csv"
    FC.fixtures_file_frame(agreed).to_csv(p, index=False)
    fx = live.read_fixtures(p)
    assert list(fx["HomeTeam"]) == ["Aston Villa", "Chelsea"]
    assert list(fx["kickoff"]) == [pd.Timestamp("2026-12-26 12:30"), pd.Timestamp("2026-12-26 15:00")]


@pytest.mark.parametrize("dates,label", [(["2026-12-19", "2026-12-21", "2026-12-20"], "19-21 Dec"), (["2026-12-26"], "26 Dec"),
                                         (["2026-12-29", "2027-01-02"], "29 Dec-2 Jan")])
def test_date_label(dates, label):
    assert FC.date_label(dates) == label


def test_only_urgent_or_real_problems_trigger_the_email():
    far = {"kind": "missing", "kickoff": pd.Timestamp("2027-01-02 15:00"), "home": "a", "away": "b", "detail": ""}
    near = {**far, "kickoff": pd.Timestamp("2026-12-23 15:00")}
    bad = {**far, "kind": "disagree"}
    assert FC.actionable([far], NOW) == []
    assert FC.actionable([far, near, bad], NOW) == [near, bad]


def test_cli_end_to_end_on_samples(tmp_path):
    matches = tmp_path / "m.csv"   # every name the samples use must be in matches.csv, or the run stops
    pd.DataFrame({"Date": ["2026-12-20", "2026-12-21", "2020-01-01", "2020-01-01", "2020-01-01"],
                  "HomeTeam": ["Arsenal", "Chelsea", "Tottenham", "Ipswich", "Everton"],
                  "AwayTeam": ["Man United", "Aston Villa", "Coventry", "Hull", "Chelsea"]}).to_csv(matches, index=False)
    out, body, gh = tmp_path / "out", tmp_path / "issue.md", tmp_path / "gh.txt"
    out.mkdir()
    rc = FC.main(["--matches", str(matches), "--fd", str(S / "fd_fixtures_sample.csv"), "--log", str(tmp_path / "none.csv"),
                  "--pl-fixtures", str(S / "pl_fixtures_sample.json"), "--pl-teams", str(S / "pl_teams_sample.json"),
                  "--out-dir", str(out), "--issue-body", str(body), "--github-output", str(gh), "--now", "2026-12-22 10:00"])
    assert rc == 0
    files = list(out.glob("fixtures_auto_2026-12-22.csv"))
    assert len(files) == 1 and len(pd.read_csv(files[0])) == 2
    assert "n_freeze=2" in gh.read_text() and "label=26 Dec" in gh.read_text() and "issue=yes" in gh.read_text()
    assert "Tottenham v Coventry" in body.read_text() and "@Dhruv1956" in body.read_text()
    assert "Hull v Aston Villa" not in body.read_text()      # 27 Dec is more than 72 hours away: log only


def test_cli_exits_non_zero_on_an_unmapped_name(tmp_path):
    matches = tmp_path / "m.csv"
    pd.DataFrame({"Date": ["2026-12-20"], "HomeTeam": ["Arsenal"], "AwayTeam": ["Chelsea"]}).to_csv(matches, index=False)
    rc = FC.main(["--matches", str(matches), "--fd", str(S / "fd_fixtures_sample.csv"), "--pl-fixtures", str(S / "pl_fixtures_sample.json"),
                  "--pl-teams", str(S / "pl_teams_sample.json"), "--out-dir", str(tmp_path), "--now", "2026-12-22 10:00"])
    assert rc == 2
