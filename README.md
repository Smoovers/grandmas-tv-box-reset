# kalshi-scanner

Read-only scanner. Compares Kalshi NFL moneyline prices with de-vigged sportsbook lines and opens a GitHub issue (phone notification) when a contract clears your rules. It never trades and never uses a Kalshi key.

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
- Odds credits: sportsbook odds are fetched only when a game kicks off within 7 hours, at most every ~28 minutes (~300 of 500 credits/month).
- Actions minutes: every 10 min on game-day hours, about 1,450 of 2,000 free private minutes. Change `*/10` to `*/15` in `.github/workflows/scan.yml` if usage runs high.

Not financial advice. Moneylines only for now; spreads, totals and props are next.
