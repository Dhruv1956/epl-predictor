# EPL Match Outcome Predictor

**Website: https://dhruv1956.github.io/epl-predictor/** (predictions, findings and the maths; needs GitHub Pages switched on, see "Website" below).

Predicts P(home win), P(draw) and P(away win) for Premier League matches. The models are
independent-Poisson goal models fitted by weighted, ridge-penalised maximum likelihood with
exponential time decay. The log-likelihood and its gradients are derived by hand and implemented
in NumPy/SciPy only (no high-level modelling libraries); the gradients are checked against
numerical gradients in the tests. Predictions are scored with log loss and Brier score against
bookmaker odds with the margin removed.

## Result

The models are about 0.01 to 0.02 log loss behind the bookmakers on the test window. The
shots-on-target stage (v2) closes part of the gap, but the evidence for it is suggestive, not
conclusive.

Test window = 2023/24 to 2025/26 (1,140 matches); validation window = 2021/22 to 2022/23.
"Gap" is log loss minus the bookmakers' Avg odds with the margin removed (0.9650).

| Model | Val log loss | Test log loss | Test gap to Avg odds |
|---|---|---|---|
| v0-poisson (model B: Poisson) | 0.9736 | 0.9852 | +0.0202 |
| v1-working (closed doors + promoted two-stage) | 0.9733 | 0.9815 | +0.0165 |
| v2-shots (v1 + shots, shots_xi=1.0, xi=1.5) | 0.9740 | 0.9770 | +0.0119 |
| Bookmakers (Avg odds, margin removed) | | 0.9650 | |

**Limitations**

- These windows were viewed many times while choosing models and hyperparameters, so the numbers
  are indicative rather than clean out-of-sample results. The live log (below) is the independent
  check.
- v2 versus v1: the change in log loss is -0.0034 +- 0.0030 in the early window (2018-21),
  +0.0007 +- 0.004 in validation, and -0.0045 +- 0.0025 in test. Pooled across the three windows it
  is about -0.003 +- 0.0017, roughly 1.9 standard errors. Suggestive, not conclusive.
- The promoted-team offsets (v1) are unproven.
- No injuries, line-ups or other information beyond results, shots and odds is used.

## Where to look

| Path | Contents |
|---|---|
| `src/` | Model and pipeline code: `poisson.py` (likelihood, gradients, fitting), `walkforward.py` and `metrics.py` (time-based evaluation, log loss, Brier), `data.py` and `audit.py` (loading and data checks), `live.py` (frozen predictions), `explain.py`, `site.py` |
| `tests/` | pytest suite (74 tests), including numerical-gradient checks of the hand-derived gradients and tests on synthetic data with known parameters |
| `live/` | `predictions_log.csv`: append-only log of predictions frozen before kickoff (round 1, 23-25 Oct 2026, is frozen for v0, v1 and v2). `explanations.jsonl`: why each prediction was made |
| `reports/` | `checkpoint1_report.pdf`, `checkpoint2_report.pdf`, plus the tables and CSVs behind them |
| `docs/` | Static weekly website (`index.html`), suitable for GitHub Pages |
| `notebooks/` | Exploration and plots only |
| `PLAN.md`, `CLAUDE.md` | The project plan and working rules |

## Reproducing

**Environment.**

```bash
conda env create -f environment.yml
conda activate epl
```

**Data.** Match data comes from [football-data.co.uk](https://football-data.co.uk/englandm.php)
(`E0_<SEASON>.csv` files in `data/raw/`, which are committed). On the author's network the
`football-data.co.uk` host times out, so PLAN.md documents a `curl --resolve` command that works;
see [Data download in PLAN.md](PLAN.md#data-download). Then build the cleaned table
(`data/processed/` is not committed):

```bash
python src/data.py
```

**Tests.**

```bash
python -m pytest -q
```

**Weekly routine.** Put the upcoming fixtures in `data/live/fixtures.csv`, then:

```bash
python src/data.py                                         # rebuild the match table with new results
python -m src.live predict --fixtures data/live/fixtures.csv   # freeze predictions (append-only)
python -m src.live score                                   # score frozen predictions once results arrive
python -m src.site                                         # regenerate docs/index.html
```

`python -m src.site` also writes `docs/artifact.html`, a fragment for another tool; it is
git-ignored.

## Backtest (rounds already played)

`python -m src.backtest_weeks` replays every round of the current season: for round *k* each model is refitted
using only matches played before that round's first kickoff, predicts the round, and is scored against the real
results and the bookmakers (margin removed, average odds). It writes `backtest/` (a log in the same format as
`live/predictions_log.csv`, per-match explanations, and a note on skipped rounds) and `reports/backtest_season.csv`.
`python -m src.site` then adds a **Backtest** tab next to the live predictions.

This is not a substitute for the live log: the code and settings were fixed before these rounds were examined,
but the matches had already been played when the test was run. Rounds with a team that has no earlier match in
the data (round 1 for a newly promoted side) are skipped. `tests/test_backtest.py` checks that the training set is
exactly the matches before each round, and that changing the results inside a round cannot change its predictions.

### One-command refresh after each matchweek

`bash scripts/refresh.sh` downloads the new results, rebuilds `matches.csv` and the shots table, scores the live log,
refreshes the backtest and rebuilds the website. If football-data.co.uk has not published new results yet it changes
nothing and says so. On a network that inspects HTTPS (some college Wi-Fi), the download fails with a certificate
error; use a phone hotspot rather than disabling certificate checks.

## How the automation works and how to run it by hand

Two GitHub Actions workflows (in `.github/workflows/`) do the weekly chores. Both run on Ubuntu with Python 3.10 and numpy, scipy, pandas and pytest.

- **refresh** runs every day at 07:00 UTC, and on demand. It runs `scripts/refresh.sh` (download the latest results from `football-data.co.uk`, rebuild `data/processed/`, score the live log with `python -m src.live score`, rerun the backtest, rebuild the site), then the full test suite, then `python -m src.append_only`. Only if all of that passes are the changes committed, as `github-actions[bot]`, with the message "Auto-refresh results, score, rebuild site (YYYY-MM-DD)", and pushed to `main`. If nothing changed, nothing is committed.
- **freeze** runs when a new `data/live/fixtures_mw*.csv` is pushed, and on demand with the fixtures path as an input. It refreshes results first, then runs `python -m src.live predict --fixtures <file>` (matches that have already kicked off are skipped), checks append-only, runs the tests, rebuilds the site, and commits and pushes.

**Safety rules the workflows enforce.** `live/predictions_log.csv` and `live/explanations.jsonl` may only gain lines at the end (the old bytes must be an exact prefix of the new file), and `live_late/` must not change at all. A failed step, test or check stops the run before the commit, and GitHub emails the failure. There are no force pushes, and `scripts/ci_commit.sh` refuses to commit anything outside the data, record and site folders.

**By hand.**

```bash
bash scripts/refresh.sh                 # what the refresh workflow runs (use a hotspot if your network blocks the site)
python -m src.append_only               # check the frozen files only grew
gh workflow run refresh                 # start the refresh workflow on GitHub
gh workflow run freeze -f fixtures=data/live/fixtures_mw17.csv   # start the freeze workflow for a fixtures file
gh run list --limit 5                   # see how they went
```

The runners reach `football-data.co.uk` directly. The pinned-address `curl --resolve` workaround in `scripts/refresh.sh` is only for networks that cannot, and the workflows switch it off with `REFRESH_NO_PIN=1`.

### Automatic freezing (the `auto-freeze` workflow)

Every 6 hours (and on demand) the **auto-freeze** workflow refreshes results, then freezes the next matches without any hand-made fixtures file. It exists because a fixtures list typed by hand was wrong once (bug 11) and two rounds were missed (bugs 23 and 26).

1. It reads the upcoming fixtures (next 14 days) from **two independent public sources**: football-data.co.uk's `fixtures.csv` (E0 rows) and the official Premier League API behind `fantasy.premierleague.com` (public, no login, UTC times, also gives the round number).
2. Team names are mapped to the names in `data/processed/matches.csv` (`ALIASES` in `src/fixture_check.py`). A name that does not map is an error that fails the run, never a guess.
3. A match is frozen only if **both** sources agree on home team, away team and date, and the kickoff times are within 30 minutes. The earliest of the two kickoff times is used.
4. It must also not have kicked off, not already be in `live/predictions_log.csv`, and its round must be ready: the previous round's results are in, **or** it kicks off within 48 hours (so a late result can delay a freeze but never cause a missed match). Freezing uses the same code as `python -m src.live predict`, with football-data's odds attached when it has them.
5. The agreed fixtures are saved to `data/live/fixtures_auto_YYYY-MM-DD.csv`, then the append-only check, the tests and the site rebuild run, and the bot commits "Auto-freeze N matches (dates), sources agree".
6. If the sources disagree (or one lacks a match that kicks off within 72 hours), nothing is guessed: a GitHub issue titled **Fixture check needed** is opened or updated, which emails the owner, and it closes itself when the sources agree again. Matches further ahead that football-data has not published yet (it lists about one round) are only noted in the run log.
7. If a download fails, the run fails and GitHub emails the owner. Frozen rows are never touched and nothing is force-pushed.

By hand: `python -m src.fixture_check --dry-run` shows what it would do, and `gh workflow run auto-freeze` starts it on GitHub. Pushing a `data/live/fixtures_mw*.csv` still starts the older **freeze** workflow, which is the manual route.

## Website

`python -m src.site` builds `docs/index.html`, one self-contained page with three sections: **Predictions**
(every locked forecast, results, and the backtest), **Findings** (model ladder, season-by-season gap to the
bookmakers, shots evidence, live and backtest tables, what did not work, limits) and **Method** (the maths).
Findings numbers come from the CSVs in `reports/` (`src/findings.py`; `tests/test_findings.py` checks them).

To publish: repository Settings, Pages, Source = "Deploy from a branch", Branch = `main`, folder = `/docs`.
The site is then at https://dhruv1956.github.io/epl-predictor/ . Add that address to the repository's
"About" box (Website field) so it shows on the repo's front page.
