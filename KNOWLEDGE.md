# What we learned from the screenshots (and what the code does about it)
Status: DONE = in code, TEST = needs a held-out test, SKIP = not usable here, with reason.
Sources are Twitter guides (illustrative numbers, "not financial advice"). Treated as ideas to test, not proof.

| # | Lesson | Status |
|---|---|---|
| 1 | Start from the market price as the prior; the model only nudges it (log-odds update). Never "ask who wins". | DONE (soccer): every sample logs an "anchored" fair = market log-odds + 0.5 x (model - market). TEST: do raw-gap picks beat anchored ones? |
| 2 | LLMs/models are overconfident at 65-92%; calibrate (Platt / temperature) before sizing. | TEST: fit temperature on out-of-sample games; our US models already lose to Kalshi on log loss |
| 3 | Grade by Brier / log loss vs the market on 300+ out-of-sample markets. Beat the book or no edge. | DONE for log loss (Kalshi beat my model in NFL/NBA/NHL). Soccer: gate not passed with real prices yet |
| 4 | Fee + half spread + model error must be beaten. Cheap shares are taxed hardest. | DONE: min edge 12 pts after fee, spread <= 6c, ask 10-90c |
| 5 | Quarter Kelly, shrink edge by 0.5-0.7, cap per EVENT not per ticker, same game = one bet. | PARTLY: one position per game, 5% stake. Their Monte Carlo: full Kelly hits a 30% drawdown in 100% of paths; quarter Kelly 32%. Your 3/5-bankroll rule is the "full Kelly and worse" case. |
| 6 | Closing line value (CLV) / markout: did the price move toward us after we bought? Earliest sign of real edge. | DONE: wp/report_soccer.py prints markout at +10/+30/+60 min and at kickoff for every paper pick |
| 7 | Hundreds of bets are needed: n = (z x sd / edge)^2, ~620 bets for a 10% edge. 10 wins prove nothing. Add 10 imaginary wins and 10 losses to any record. | DONE as a rule for reporting: no "it works" until 300+ picks |
| 8 | Win rate lies; judge by ROI/units and price paid. Underdogs lose more than they win. | DONE in reports |
| 9 | Multi-outcome check: if Home+Draw+Away YES cost < $1 after fees, it is a locked profit (check depth). | DONE: engine checks all three YES asks every minute, logs overround, alerts "SOCCER ARB" (paper) |
| 10 | Poisson goals grid: price Totals, BTTS, spread, exact score from lambda. The edge is in THIN markets and the minutes after news, not the liquid winner line. Dixon-Coles nudges draws up. | TEST (biggest open idea): derive lambda from sportsbook total + spread, price Kalshi's thin goal/BTTS/spread markets. Engine now prints every Kalshi soccer series so we know which exist |
| 11 | Lineups drop ~1h before kickoff; that hour is when goal lines mis-price. Do not enter pregame before lineups. | DONE: pregame picks only within 75 min of kickoff (the 2:01 AM Besiktas pick, 6h early, would now be blocked) |
| 12 | Trust liquidity that trades, not displayed walls; thin overnight/weekend books sweep and revert. | PARTLY: liquidity cap in replay; engine now logs any size/liquidity fields |
| 13 | Copy-trading trap: your fill is worse than the whale's, the edge is gone in 30s. | SKIP: we do not copy wallets |
| 14 | Smart money = pre-news accumulation + consistent positive CLV across many trades; leaderboard profit is the weakest signal. | SKIP for now (needs wallet data) |
| 15 | Rule-trap parsing: contract fine print vs headline (cutoffs, sources). | TEST: read Kalshi rules for soccer markets (regulation time only? extra time?) before any cup game |
| 16 | Logical arbitrage between nested markets (A implies B). | TEST later (e.g. Home win vs Home win-or-draw if listed) |
| 17 | Sub-second news extraction. | SKIP: polling from Actions is 60s, not 1s |
| 18 | 5-agent LLM committee + extremizing. | SKIP: no LLM in the loop; our model is code (free) |
| 19 | Capital velocity: compare edges per day locked. | DONE by default: same-day soccer |
| 20 | BTC 15-minute markets: fair value from distance, time, volatility; fat tails; fee parabola. | NOT STARTED: separate project if you want it |

## Reality checks on the sources
- "6-0, +92%" VIP card: 6 plays but only 3 games (Belmont x3, Sacred Heart x2, McNeese x1). By the guide's own rule that is about 3 bets, and one day. It is an ad.
- Their own soccer article says the big lines agree with the model almost perfectly, and the edge is thin markets and post-news minutes. That matches our finding: no pregame edge on the liquid winner line.
