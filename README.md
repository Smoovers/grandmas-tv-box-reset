# Claude Prediction Market Lab (Kalshi) - PAPER / READ-ONLY

This repo is the designated home for everything Claude builds and tests on prediction markets. Nothing here places orders. Alerts come as GitHub issues.

## Where things are
| Area | Folder / file | What it is |
|---|---|---|
| Research log (every fail and fix) | `docs/EXPERIMENT_LOG.md` | Dated results, honest verdicts, bugs |
| Twitter-guide knowledge | `docs/KNOWLEDGE_twitter_guides.md` | Lessons from the screenshot guides, status DONE/TEST/SKIP |
| Soccer | `wp/` (`live_soccer.py`, `indep_*`, `espn_harvest.py`, `tm_*`), `data/` | Live paper forward test, independent models, ESPN/Transfermarkt/football-data |
| NFL / NBA / NHL / MLB live | `wp/live.py`, `backtest/` | Win-probability engine, replay engine |
| BTC 15-minute | `btc/` (`backtest.py`, `live.py`, `ta_test.py`) | 100k-config backtest, chart-reading test, live paper alerter |
| Pregame scanner | `scanner.py`, `board.md` | Sportsbook-comparison scanner and standing board |
| Workflows | `.github/workflows/` | Everything runs on GitHub Actions |

## Rules this lab follows
Paper only. Keys only as repo secrets, read-only. Held-out data decides, never in-sample. Log everything, good and bad. Real-money rules: pregame, singles, position cap, about 5% sizing.

## Original scanner readme

Read-only scanner for NFL, NBA, NHL and soccer (EPL, La Liga, Serie A, Bundesliga, Ligue 1, UCL, UEL) game winners, including soccer draws. Compares Kalshi prices with de-vigged sportsbook lines and opens a GitHub issue (phone notification) when a contract clears your rules. It never trades and never uses a Kalshi key.

## One-time setup
1. Get a free key at https://the-odds-api.com (500 credits/month).
2. Repo Settings -> Secrets and variables -> Actions -> New repository secret: name `ODDS_API_KEY`, value = that key.
3. Install the GitHub mobile app, allow notifications, and on this repo choose Watch -> All Activity.
4. Actions tab -> scan -> Run workflow to test once.

## Optional: portfolio sync (read-only)
Create a Kalshi API key (read-only if Kalshi offers it), then add repo secrets `KALSHI_KEY_ID` and `KALSHI_PRIVATE_KEY`. The scanner then tracks what you actually bought (with your real entry price) instead of assuming every alert was taken, and `skipped.txt` is no longer needed. It only sends GET requests.

## How it tracks
- `state.json` is committed after each run: assumed-held positions, settled results, cached odds.
- Every ENTRY alert is assumed held. Settled automatically from Kalshi results.
- Skipped one? Add its ticker (or part, e.g. `SEAPHI`) to `skipped.txt`.
- Rules (edge, caps, daily stop) are the constants at the top of `scanner.py`.

## Budget
- Odds credits (free tier = 500/month): odds are fetched only when a game kicks off within 5-6 hours, then cached 45-90 minutes. Each sport has a monthly credit budget (see `SPORTS` in `scanner.py`), scheduled runs never spend the last 100 credits (kept for your testing; manual Run workflow tests may use them down to 15), and it opens an issue when 120 are left. The free tier cannot cover every sport all month; with a paid Odds API plan set the `BUDGET_SCALE` env var (e.g. 40) in the workflow.
- Actions minutes: every 20 minutes, 6am-midnight Pacific, about 1,640 of 2,000 free private minutes.
- The run log lists any Odds API games it could not match to a Kalshi market ("unmatched"). Paste that to Claude to fix team-name matching.

Not financial advice. Game winners only (moneyline / 3-way); spreads, totals and props are next.
