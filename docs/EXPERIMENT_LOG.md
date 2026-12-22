# Experiment log (everything, good and bad)

Fake-money replays on Kalshi sports markets. Paper only. Nothing here places a trade.
Target set by Jacob: very large ROI on short windows, laddering up (2 wk, 4 wk, 2 mo, 3 mo, 6 mo, 1 yr).
Rule I follow: a change only counts if it fixes a real error. Anything tuned on a window is retested on a window it never saw.

## Bugs found and fixed
| # | What went wrong | Effect | Fix |
|---|---|---|---|
| 1 | Live engine lost the pregame line once a game started (Seahawks at Eagles) | Fake 36-pt edge, false Eagles 62% alert | Require a pregame line, add 20-pt model/market gap guard, NHL/MLB late-game only |
| 2 | NBA spread sign inverted | NBA model wrong way round | Retrained with positive = home favored, refit sigma 11.9 |
| 3 | Replay never settled positions | $100 -> $100 meaningless | Settle remaining at end |
| 4 | Settlement needed t > end + step, never true | Exposure cap filled after 12 trades, Dec 1-4 only | Settle at t >= end |
| 5 | Kalshi 429 rate limits | Runs died | Paced requests + retry |
| 6 | Kelly sizing divided by zero at prices near 99c | Run crashed after 80 min | Skip when cost >= 0.995 |
| 7 | Every rerun re-downloaded Kalshi history (80 min) | Slow iteration | Cache downloads |
| 8 | Pregame entries had no live clock | Crash (IndexError) | Use "pregame" label |
| 9 | Suspected soccer rating leakage | None found: soccer data ends May 2026 | No change needed |

## Results so far (fake $100, soccer/NHL/NFL/NBA as noted)
### December replay, all four sports, 5% sizing
- Overall +39%. Soccer +42, NHL +19, NBA -1, NFL -21.
- Sizes: 2% +14%, 5% +39%, 10% +49%, 20% +21% (worst drop 79%).
- Jacob's rule (60% when sure, 10% when unsure): -42%, drop 96%. All-in under $20: -91%.
- Trust Kalshi more in US sports: no improvement. Gap caps (12 pts / 10 pts): NFL/NBA/NHL stayed negative; 10-pt cap removed all US trades.
- Lesson: Kalshi beats my model on NFL, NBA, NHL (log loss 0.396 vs 0.417 NFL; 0.503 vs 0.515 NBA; 0.360 vs 0.371 NHL). Live trading of those is off.

### Pregame + live (NFL/NBA, December)
- Live-only $78. Pregame entry on spread-implied line: 0 trades under a 10-pt gap, $80 at 20 pts. No added value; Kalshi pregame already matches the spread.

### Exit rules (soccer + NHL, 5%, YES bets only, no liquidity limit)
| Rule | Oct | Nov | Dec |
|---|---|---|---|
| current model rule | +38 | +8 | +73 |
| never sell | +60 | +241 | +16 |
| sell only to cut losses | +50 | +206 | +43 |
| sell only to take profits | +39 | +58 | +66 |
All positive in all three months, but with no liquidity limit (optimistic fills).

### NO bets (soccer, no liquidity limit)
YES-only vs YES+NO improved 4 of 6 cases; December most. No-draw bets won 55 of 58 (95%) - almost certainly stale prices, not real.

### Liquidity-limited sweep (soccer, YES+NO, sell only to cut losses, bets capped at 25% of last 2 minutes of traded volume)
| Setup | Oct | Nov | Dec | Worst | Drop |
|---|---|---|---|---|---|
| base 5% | -27 | -9 | +298 | -27 | 66% |
| edge 12 pts | -15 | +70 | +91 | -15 | 34% |
| strict, 10% | -59 | -18 | +102 | -59 | 72% |
| strict, 15% | -67 | -13 | +139 | -67 | 82% |
| strict 10%, no liquidity limit | -48 | +102 | +356 | -48 | 65% |
Finding: no setup profitable in all three months once fills are realistic. Bigger bets made bad months worse.

### Factors test (241k soccer matches, out of time 2023+)
Form, goal-diff form, home/away split, head-to-head, rest days added nothing beyond the sportsbook price (log loss change within +/-0.0001). Injuries not testable with this data.
- Sportsbooks slightly under-rate heavy home favorites (about 3-4 pts at 65%+ implied); after fees it is a ~0-3 pt effect.

### Board search (Sat Dec 19, 11:30 PM PT)
67 games, 6 sides each (home/away/draw YES and NO). Best edge after fees: +0.9 pts (Eredivisie). Nothing over the 4-pt alert line. NEC and Celtic wins were -4.2 and -4.8 pts.

## Open items
- Soccer live forward test with REAL bid/ask and depth from the order book (not last trade). Paper only.
- Goals (over/under) and prop pricing: not built.
- Real sportsbook line history for NFL/NBA pregame backtests: not available.

## Honest status
Best realistic result so far is roughly break-even to modest. Nothing is near the target. I will keep adding rows here for every run, including failures.

## Sun Dec 20 (12:05 AM PT) - soccer forward test built
- New: wp/live_soccer.py + live_soccer.yml. Prices all six sides (Home/Away/Draw YES and NO) with the Elo-Poisson model, compares with Kalshi's REAL bid/ask (not last trade + 1c). Paper only. Entry needs 12-pt edge held 2 polls, ask 10-90c, spread <= 6c. Exits only to cut losses. Every pick labelled pregame or live. Logs every sample to soccer_log.jsonl.
- Smoke test (6 min): ran clean, saw 5 pregame games. Problem: Kalshi 429 rate limits from scanning ~60 soccer series every poll.
- Fix: scan all series once, then only series with games in the next 3 days, paced requests.
- Full run launched 12:05 AM PT (175 min). Second run scheduled ~2:55 AM PT to cover the live European morning games.
- Known weak spot: ratings are from May (no data since), so the model can be wrong on teams that changed since. MAX_DISAGREE 30 pts guards against the worst of it.

## Sun Dec 20, 2:30 AM PT - knowledge injection (20 pages of screenshots)
- Full list with status in KNOWLEDGE.md.
- First forward-test pick (issue #2, NO Besiktas, 6h before kickoff, model 16 pts off market) shows the weakness: no lineups, stale May ratings. Added: pregame picks only within 75 min of kickoff; anchored fair (log-odds shrink toward market) logged on every sample and pick; 3-outcome YES arb check; markout/CLV report (wp/report_soccer.py); print of all Kalshi soccer series.
- These take effect on the 2:55 AM run. The first run (started 12:05 AM) uses the old rules.

## Sun Dec 20, 2:30 AM PT - BTC 15-minute added (Jacob asleep, running unattended)
- Kalshi KXBTC15M: 15-minute window, YES if the 60s average of CF Benchmarks BRTI at the close >= the 60s average at the open (strike = floor_strike). Market is open during the window. Candlesticks give real 1-minute yes bid/ask. History reaches back about 30 days (~3,000 windows), NOT 20,000 real windows. Coinbase, Kraken, Bitstamp, Binance.US 1-minute prices are reachable from Actions.
- btc/backtest.py: fair P(Up) = Phi(ln(S/K) / (vol x sqrt(minutes left + extra))), 20,000 random strategy configs, picked on the first 60%, chosen on the next 20%, reported ONLY on the last 20% (never used to choose); 20,000 bootstrap resamples; quarter-Kelly $100 replay and a 20,000-path one-week bootstrap of the $100 start. 20,000 = configs and resamples, not 20,000 independent windows.
- 1-day smoke test: my model lost to Kalshi's mid on Brier at every minute (BSS -14% to -36%). Live smoke test shows the same pattern near the close: model 5-15% Up while Kalshi trades 2-6%. Hypotheses: BRTI vs Coinbase basis, fat tails overstated, averaging window. Full 33-day run decides.
- btc/live.py (paper only, GitHub alerts): entry only on 15+ pt edge held 3 polls, max 4 per hour until the backtest picks parameters. Quarter Kelly (0.6 edge haircut, 5% cap).
- Soccer sizing changed to quarter Kelly too.
- Honest note on "$100 to $10,000 in a week": that is 100x in 672 windows, about 0.7% average log growth every window, while the fee at 50c is ~3.5% of the stake per trade. The successes people post are the survivors; the blown-up ones are not posted. The backtest will show the real distribution (p_ge_10000).

## Sun Dec 20, ~2:50 AM PT - BTC 15m backtest RESULT (3,128 real windows, Nov 17 - Dec 20, real 1-min bid/ask)
- Model quality gate FAILS: my fair value vs Kalshi mid, Brier skill score -0.9% (min 3), -1.5% (min 6), -2.7% (min 9), -5.7% (min 12). Kalshi is slightly sharper everywhere, most near the close.
- 20,000 random configs, picked on train (first 60%), chosen on validation, reported on test (last 20%, 626 windows): chosen config test ROI -14.4% on 27 trades; 20,000 bootstrap resamples: 5th-95th percentile -62% to +44%, P(ROI>0) = 32%.
- Null check: of 4,952 configs with enough trades, 41.6% were positive on test (about a coin flip), median -2.1% (the fee). The best-looking train/validation configs did not hold up (train +17.7%, validation +60% on 17 trades, test -14%). Classic overfitting.
- Quarter Kelly, $100 start, one-week bootstrap (20,000 paths): median $94.6, 5th pct $63, 95th pct $150, P(>= $1,000) = 0%, P(>= $10,000) = 0%.
- Conclusion: with Coinbase price + volatility only, there is no edge in Kalshi's 15-minute BTC market. It does NOT prove no edge exists. Untested: lag between Coinbase moves and Kalshi's quotes at 15-second resolution (btc_log.jsonl is collecting it), BRTI-vs-Coinbase basis, order-flow, time-of-day patterns.

## Sun Dec 20, ~3:10 AM PT - Transfermarkt feature test (27k games, 11 leagues, 2018-May 2026; train <2023-07, test 9,980 games after)
Out-of-time multinomial log loss (lower is better), results only, no odds: base rate 1.0745; Elo 0.9783; Elo+regulars-missing 0.9784; +manager form/new manager 0.9782; +formation family (3-back/5-back) 0.9778; +rest 0.9784; all together 0.9779.
Read: the gains are 0.0005 or less, i.e. noise. Crude lineup-absence (count-based, no player quality), manager form, formation family and rest do not add information beyond team strength. Needs better versions (player quality via goals/xG, injuries) before concluding more. Script wp/tm_features_test.py. NOTE: Transfermarkt open data ends 2026-05-24, so it is history only.

## Sun Dec 20, ~3:35 AM PT - ESPN per-match model (4,927 matches, 11 leagues, Aug 2025-Dec 19 2026; train 3,459, test 1,380 from 2026-08-22)
Out-of-time log loss (logistic): base rates 1.0682; Elo only 0.9697; +goals/shots 0.9691 (-0.0006); +possession/passing 0.9660 (-0.0037); +lineup absences 0.9667 (-0.0030); +formation/rest/congestion/goal timing 0.9691 (-0.0006). Boosted trees were worse everywhere (0.984-0.995, overfit at this sample size).
Read: best gain -0.0037 on 1,380 test games, which is inside noise (standard error of such a difference is about 0.003). Nothing here is a proven edge; the book yardstick on the older data was about 0.0225 better than Elo, so none of these features closes that gap yet. Next: larger sample (second harvest 2024-08..2025-07), per-player quality, injuries (FPL API), xG.

## Sun Dec 20, ~3:50 AM PT - BTC 15m, 100,000 configs with take/stop exits and limit entries (same 3,128 windows)
- Chosen on validation: buy NO only, in minute 10 only, NO price <= 0.66, threshold 0.127, kvol 1.37, extra 1.0, stop-loss 0.30, no take-profit, market (taker) entry. Train +13.4% (107 trades), validation +88.7% (19 trades), TEST +95.5% on only 20 trades. Quarter-Kelly $100 over the test week: $163.6. One-week bootstrap: median $165, 5th pct $96, P(>=$1,000) = 0%.
- Null across the 19,958 configs with enough trades: only 8.3% positive on test, median -15.1% (exits and limit entries cost extra fees/spread; most are worse than plain hold). So the search space is mostly losing.
- Why I do NOT believe it yet: 100,000 configs means about 1,650 configs look positive on test by luck alone (8.3% of 19,958); the winner rests on 20 trades (a bootstrap interval of +5% to +197% is wide, and it only resamples those 20); the Brier gate still FAILS (model worse than Kalshi's mid at every minute: BSS -5.7% at minute 12), so the entry signal is not a better probability than the market; there is also a plausible mechanical reason (my model overstates tails near the close, so it systematically likes NO late).
- What would make it credible: it must keep working on data that did not exist when it was chosen. Plan: forward-test exactly this rule in btc_live (paper) until 100+ trades, and run a walk-forward (rolling re-selection) backtest.

## Sun Dec 20, ~4:00 AM PT - BTC 15m "read the chart" test (technical analysis) - FAILED to beat Kalshi
Features (Coinbase 1-min): momentum 1/5/15/30m, RSI, breakout vs 30m high/low, mean reversion, vol-regime ratio, acceleration, plus fair-value z. Train first 70% of windows (2,189 per minute), test last 30% (939). Brier on test (lower better), difference vs Kalshi mid:
- minute 3: mid 0.2073; mid+TA +0.0015 (worse); TA only +0.0042; fair-z +0.0043
- minute 6: mid 0.1715; mid+TA +0.0019; TA only +0.0157; fair-z +0.0044
- minute 9: mid 0.1378; mid+TA +0.0012; TA only +0.0287; fair-z +0.0046
Every combination is worse than Kalshi's own price out of time. Fitted TA coefficients are small and flip sign between minutes (m15: -0.32/-0.27/-0.09). Conclusion: 1-minute-chart patterns on Coinbase do not predict the 15m outcome beyond what Kalshi already prices in. Not tested: order book / trade flow, funding/perp data, cross-exchange lead-lag at sub-minute resolution, scheduled-event times.

## Sun Dec 20, ~4:40 AM PT - ESPN model, two seasons (8,411 matches, Aug 2024-Dec 2026; train 5,967, test 2,356 from 2026-03-14)
Logistic out-of-time log loss: Elo only 0.9872; +goals/shots 0.9797 (-0.0075); +possession/passing 0.9802 (-0.0071); +lineup absences/continuity 0.9781 (-0.0091); +formation/rest/congestion/goal timing 0.9792 (-0.0080). Base rate 1.0684.
Read: with double the data the extra information is a consistent -0.007 to -0.009, larger than noise (about 0.003) but still small. Caveat: Elo here only has one season of warm-up (starts 1500 in Aug 2024), so part of the gain is just better strength estimates, not new football insight. The yardstick gap to the books (about 0.02) is not closed. Next: seed Elo from the 2018+ Transfermarkt history, add xG and injury news.

## Sun Dec 20, ~4:55 AM PT - Red-card miss (issue #4, NO Bologna @ 0.57, Fiorentina v Bologna, 1-1 min 55)
Cause: soccer live model assumes 11 v 11. Fiorentina had a red card, so Kalshi priced Bologna up (NO Bologna cheap) and my model read that as value. The edge was the model's blind spot, not the market's mistake. Fix pushed: live_soccer.py counts red cards from the scoreboard (details with redCard / "Red Card") and blocks any NEW entry once one appears; reds is logged on every sample. The currently running forward-test run started before the fix, so it still uses the old code; the fix applies to the next run.
TODO (not built): model the red-card effect itself (fit on ESPN harvest events: scoring-rate multipliers for 10 v 11 by minute); NBA ejections/foul-outs/star injuries, MLB starter pitch count and bullpen, NFL QB injury, in wp/live.py; generic rule: skip live entries when state the model cannot see (card, injury, ejection, weather delay) has changed.

## Sun Dec 20, ~5:20 AM PT - BTC late-window study (model-free; real asks/bids, fees; 3,128 windows; first 60% vs last 40%)
- Scalping (buy at ask, sell at next minute's bid): average -3.5 cents per round trip in BOTH halves; NO cell of 84 (minute x side x price bucket) was positive in both halves. Spread + two fees eat it. "Take small profit each time" is not viable as a taker strategy on this market.
- Hold to settlement: average ROI -4.2% (first 60%) and -5.8% (last 40%); 5 of 84 cells positive in both halves, fewer than the ~20 expected by luck, i.e. no pattern beyond noise.
- One lead worth a forward test: minute-10 NO at 5-15c: won 12.9% / 12.0% vs priced 9.6% / 9.5%, hold ROI +22% / +14% (n=186 / 133). That is about 1.5-2 standard errors; the 100k search independently picked "NO late, minute 10" too, so it is not a fresh independent confirmation.
- Action: pre-registered forward test btc/rule_forward.py (workflow btc_rule): RULE_A minute-10 NO 5-15c; RULE_B minute-9 NO 70-85c; 1 paper contract each; logs all minute 8-13 snapshots; results go to btc_rule_state.json / btc_rule_log.jsonl. Rules are frozen; judge after 100+ trades.

## Sun Dec 20, ~5:35 AM PT - BTC lead-lag on the live 15-second log (702 samples, 13 windows, 3 hours, one regime) - FIRST SIGN OF SOMETHING, BUT NOT TRADABLE HERE
- Coinbase's move over the last 30s predicts Kalshi's mid change over the next 30-60s: correlation +0.55 / +0.42; 57% of 15s polls show an unchanged Kalshi quote while Coinbase moves every poll. Kalshi quotes lag the spot price.
- Simulated trade (taker both ways, fees both ways, median spread 1c): when Coinbase moved >= 3bp in 30s, buy the side it moved toward, sell 60s later at the bid: avg +3.7c per contract, 62% wins, positive in both halves; >= 5bp: +7c (n=51).
- BUT latency kills it: enter 0s after the signal +3.4c; 15s later -0.9c; 30s later -3.7c; 60s later -5.2c. The lag is shorter than one 15-second poll, so only a sub-15-second, automated, order-placing system could capture it.
- Caveats: signals overlap heavily (about 143 rows from only 13 windows, so far fewer independent bets); 3 hours; REST quotes may be cached and staler than the true orderbook, which would make the 0s result partly an artifact; depth/size unmodelled.
- Our setup (GitHub Actions poll every 15s, read-only, no order placement) cannot trade this, and I will not place orders. Status: real-looking inefficiency, currently uncapturable. Next: measure staleness directly (REST vs orderbook endpoint), log at 2-5s resolution for a few windows, collect a day+ of data.

## Sun Dec 20, ~7:15 AM PT - IMPORTANT CORRECTION: the BTC "lead-lag edge" was a stale-quote artifact
3-second collector (1,647 samples, 6 windows, 13:30-15:00 UTC) compared Kalshi's REST /markets quote (what btc_live, live_soccer and the scanner read) with the real orderbook top-of-book:
- REST yes_bid differs from the orderbook 92% of the time, yes_ask 97%; mean mid difference 4.6 cents. REST quotes are stale/cached.
- On REAL orderbook prices there is no lead-lag: correlation of Coinbase's last 6-15s move with the next 3-30s mid change is about -0.02 to -0.05. The scalp loses about 5 cents per trade at every latency from 0 to 15s (win rate ~25%).
- So the earlier +3.7c "lag edge" (REST log) was Kalshi's cached quote lagging, not a tradable inefficiency. Good thing it was caught before anyone traded on it.
Consequences / fixes: (1) btc/rule_forward.py now prices on the real orderbook (REST logged alongside); the first run (REST-priced, ~2h) was cancelled and the test restarted. (2) wp/live_soccer.py re-prices every entry on the real orderbook and skips if the real ask kills the edge (applies from the next run; the current soccer run still uses REST). (3) Earlier paper picks (#2, #3, #4) and any live-engine "edges" used REST quotes and may be partly artifacts. (4) Historical candlestick backtests were not affected (they use recorded bid/ask history, not this cache), but their fill assumption is still optimistic.

## Sun Dec 20, ~8:20 AM PT - soccer forward test, picks so far (paper, 7 picks incl. issues #2-#8; REST-priced, no red-card fix for most)
Live picks: Everton NO (ask 0.75, CUT -0.15 though the price later moved +20 pts our way = cut too early), SC Cambuur NO (ask 0.61, CUT -0.84, later +13), Venezia YES (ask 0.61, price collapsed -28 to -55 pts after entry, CUT -1.74; model 76% vs market 61% was the model missing something about the game state), Celta Vigo YES (ask 0.20, open), Bologna NO (known red-card miss). Pregame: Hoffenheim NO, Besiktas NO open. Tiny sample, every live pick used REST quotes (stale) and a model with May ratings; the paper bank is $47 flat because positions are only booked at settlement/cut. Honest read: live entries where the model disagrees most with the market are mostly the model being wrong about state. New run (orderbook re-pricing + red-card gate) dispatched ~16:19 UTC.

## 2026-12-20 — Soccer "ball knowledge" upgrade
- **Stale ratings found and fixed.** wp/soccer_model.json ratings stopped at May 2026 (BOM-mangled `Div` column hid the 2026-27 rows). Replayed 1,435 results through Dec 16. live_soccer.yml now runs fd_full.py + refresh_ratings.py before each run (refresh only replays matches after `refreshed_through`).
- **Red cards** (wp/redcard_fit.py, 1,005 single-red games): red-card team scores x0.55 [0.50,0.60], opponent x1.70 [1.62,1.78] for the rest of the match. Stable early/mid/late. Wired into live probs (wp/knowledge.py).
- **Lineups / rotation** (wp/lineup_fit.py, 4,451 out-of-time games): missing regulars + changes vs last XI + formation shift add only +0.0012 log loss (CI +0.0003..+0.0021). Goal-contribution-weighted version: +0.0006, CI crosses 0. Used as a tiny rate adjustment and as a rotation BLOCK on tier calls (>=5 changes or >=3 regulars out), not as a big input.
- **Tiers** (wp/tiers_backtest.py, 11,883 matches 2023-07+ with closing odds): model is calibrated. WIN >=65%: said 74.5%, hit 75.4% (market 72.0%); with market agreeing 77.7%. NOT-LOSE >=82%: said 88.4%, hit 89.5% (market 87.2%); with market agreeing 90.3%. When model >=82% but market <75% (n=112): hit 75.0%, market was closer than model. => tier calls require market agreement. Edge over market is ~1-2 pts, i.e. tiers are about being right often, not about beating the price.
- **Thesis exits** replace the model-wobble cut: exit only if score or red cards changed vs entry and the bid confirms for 2 polls; entry thesis/lineup stored on each position.

## 2026-12-20 — Dixon-Coles (from nofadsec "Poisson's draw problem" guide)
- Plain Elo-Poisson under-predicts draws: avg draw prob 23.1% vs 25.3% actual on 11,883 test matches (worst when expected goals are 2.2-2.6: 26.3% vs 29.4%).
- Fitted rho = -0.048 on 2016-2023 (24k matches), tested 2023-07+: scoreline NLL 2.9459 -> 2.9451, 1X2 log loss 0.9769 -> 0.9759, draw prob 24.1% (closes ~half the gap). rho as a function of expected goals adds nothing (0.9759). Extra draw boost fitted on train = 1.008 (no gain): remaining 1pt is a period effect (more draws since 2023), not fixed.
- Lesson kept: when the model disagrees with every draw on the board, the model is broken. Draw sides now need +4 pts more edge; rho is applied to the final-score grid (live too). Gain is small; the guide's real value was the draw guard. Market-implied rho from Kalshi totals + draw price is not built (Kalshi totals/exact-score data thin).

## 2026-12-20 — BUG: false red cards from substring match
`"red" in type_text` matched "Penalty - Sco-red". Any game with a penalty goal was counted as having a red card. Effects: (1) the original red-card gate silently blocked entries in games with penalty goals; (2) after the red-card model went live, the NO Atalanta pick (20:26 UTC) got a fake 10v11 boost: model said 84% but without a red it is 64% = the market price, i.e. zero edge. Fixed: exact match on "red card"/"second yellow card" or redCard is True. Lesson: parsing of live feeds must be checked against real samples; red-card team attribution (details[].team.id) still unverified on live data.

## 2026-12-20 — Goal quality and game state (Jacob's Atalanta-Napoli read)
- Jacob's ball-knowledge read: Atalanta's goal was a penalty, Napoli's equalizer open play, so Napoli was the better side on the pitch; "Napoli doesn't lose" (NO Atalanta) fit that. Data check (wp/goalquality_fit.py, 6,762 11v11 games, state at 41'): penalty goals are NOT measurably different from open-play goals as momentum (-0.123 vs -0.101 per goal, se 0.05/0.015). The specific situation (level, one side via penalty, n=104): open-play side outperformed Elo by +0.14 +/- 0.23 goals = right direction, not significant. His read probably rests on live shot/chance quality, which needs a live stats source (not ESPN).
- Side finding (wp/gamestate_fit.py): leaders do worse than the score implies and trailers push. Rate multipliers exp(-/+0.10*lead) on remaining goals improve out-of-time log loss at 41' from 0.8308 to 0.8256. Wired into live probs.

## 2026-12-20 — Live state from Livescore (no ESPN) + CONTROL tier
- Probed from Actions: Livescore public API works (live list, per-match statistics incl. xG, shots on/off/blocked, passes, corners, red cards per team; incidents with scorers; lineups). Sofascore/TheSportsDB/api-sports 403, FotMob 404, football-data.org needs a token.
- live_soccer.py now takes live score, minute and red cards from Livescore (ESPN remains only for the fixture list / team ids / pregame lineups until those are moved). Every log line stores xG, shots, SoT, passes, corners (`ls`) plus the CONTROL flag so a validation dataset builds up.
- Atalanta v Napoli at HT (real Livescore data): 1-2, no red cards, xG 1.05 v 1.08, shots 7 v 8. The "Napoli dominates" read was NOT visible in these stats; Jacob's read was about the 41' situation (penalty vs open-play goal). 
- CONTROL tier (Jacob's rule, UNVALIDATED: no historical live-stat data exists): 30'-70', side leads xG by >=0.25 with shot share >=55%, SoT share >=50%, pass share >=50%, isn't behind, Elo not >60 below opponent, 11v11, lineup not rotated -> paper NO on the other side, only if price <= model fair.

## 2026-12-20 — Learning from Jacob's winning combos (both settled)
- 8-leg combo ($6, 31.5 shares @19c): 8/8 won, +$25.50 (+425%). 3-leg ($30.49 -> $111.11 cash-out): all won, +$80.62.
- Legs: 11 total, all single-game outright wins or NO-on-opponent (= not lose) for teams with big class gaps, mostly in leagues with a dominant tier (Celtic, Olympiacos, Panathinaikos, PSV, Besiktas, Atletico, Brighton, Nijmegen, Bologna).
- My model: 8-leg all-win 13.1% vs 19% paid (he got a better price than my model's fair); 3-leg 27.5% vs 26.2% paid. All 11 winning = ~3.6% by my model, ~5% by the prices: could be luck (1 in 20-28) and 2 combos can't separate skill from luck. CLV (entry vs closing price) per leg is the way to tell.
- His leagues have a real pattern (wp/league_shift_fit.py, 11,883 matches, 2023-07+, shrunk shift fitted on 2023-07..2025-06, tested 2025-07+): favourites >=60% win MORE than model and market say in Scotland (75.0 vs 70.1/67.6), Greece (78.1 vs 72.2/71.3), Turkey (74.8 vs 72.1/66.5), Portugal (76.8 vs 74.9/71.6), Spain (77.0 vs 70.2/68.9); England favourites win LESS (56.0 vs 68.7/64.7). Direction held in train and test; the Brier gain from applying it is tiny (0.1975 -> 0.1974) and the market is better overall (0.1918), so the shift is applied only to the tier decision, not to prices.

## 2026-12-20 — Jacob's stated reasons, tested (wp/jacob_signals_test.py, wp/draw_prone_test.py; train 2016-2023, test 2023-07+)
- Freiburg (NO Stuttgart): "upper echelon, competitive draws/losses vs top teams at home". Home performance beyond rating predicts results (+0.064 train / +0.078 test per goal of residual, t~3) and draw-prone / narrow-result teams draw more than the model says (+1.6 pts for the top-20% draw-prone matchups, -1.0 for the bottom 20%). Real but small. The leg's safety was the draw being covered (NOT-LOSE), model 74%.
- NEC (win v bottom team, no home win yet): recent form beyond rating is real but tiny (+0.05 per goal), so weighting the matchup gap over winless home form was right; model only 61%, so the win was good but not a lock.
- Atletico (NO Celta, 'plays well on the road'): road form beyond rating did NOT hold out of time (train -0.061 t-3.1, test -0.020 t-0.7). Class gap (rating gap ~190) carried it.
- Combined his form/home/road signals cut goal-diff RMSE by only 0.16% (1.6403 -> 1.6377). Not built into the numbers yet; draw-proneness is the only one worth adding for NOT-LOSE tiers.

## 2026-12-21 Saudi Pro League ratings (new)
Livescore date feed only holds the current season (144 league games). Seeded each club from 2025-26 points/game (1450+130*(ppg-1.35); promoted clubs 1.0 ppg), replayed all 2026-27 results with the same Elo as other leagues. Stored as sa.1|Name in wp/soccer_model.json. Thin data (about 16 games per club, seed is a guess), so lower trust than the 10-year leagues. No tier calls for Saudi until validated. Script: wp/saudi_ratings.py.

## 2026-12-21 Cross-league offsets (Jacob: "Union is not competing with Arsenal")
Ratings are within-league only (each league anchored near 1450), so cross-league games (UCL etc.) were meaningless. Fitted per-league offsets from 126 cross-league UEFA games this season (Livescore, data/uefa_raw.json), ridge toward a UEFA-ranking-style prior (sigma 60): en 0, es -8, de -58, fr -88, it -106, pt -120, be -155, nl -185, tr -185, sco -229, gr -233. Log-loss total: zero offsets 104.6, prior 78.6, fit 76.7, so most of the gain is the prior; the fit is rough, NOT validated out of time. Stored in wp/league_offsets.json and soccer_model.json. Not yet used by the live bot, which still only prices same-league games. Saudi added to the bot's league map (ksa.1 -> sa.1), with no tier calls and no Saudi offset yet (Saudi never meets these leagues; AFC data only).

## 2026-12-21 Field guide "How to Find Edges in Sports Markets" (@carsonpredicts) tested on 49,862 matches, closing odds (PSC/AvgC/B365C), 11 leagues
(A) Favorite-longshot bias is real and stable (pre-2023 and 2023+). Sides priced <10% hit 5.4% vs 7.1% implied (ROI -28% at the closing line); 10-20%: 14.6 vs 15.6. Sides priced 70-80% hit 78.7% vs 74.5% implied (+4 pts; ROI +2% even after the book's margin; 78.6 pre-2023, 79.0 since). Short-priced sides are the underpriced end, consistent with the tiers and the league favourite shift.
(B) "Last week's blowout" overreaction: NOT found. Residual vs closing price after a 3+ goal win is -0.0001 +/- 0.004, after a 3+ loss -0.004 +/- 0.004. Do not build a fade-the-blowout rule.
Gap noted: every closed paper pick so far was a LIVE entry (0 pregame), so the paper test does not match Jacob's pregame-only real-money rules and CLV (entry vs kickoff price) can't be graded yet. Next: pregame paper track with CLV. Script: wp/crowd_bias_test.py.

## 2026-12-22 ~01:30 PT — Hourly cycle 1: NBA learn-the-game (wp/nba_learn.py; 6,588 regular-season games 2021-22..2026-27, 6,579 with closing spread; data: sportsdataverse schedules + pbp spreads)
Health: live_soccer running + chaining, scan succeeding (last fail was 12-21 06:39, since fixed/green).
Guesses written BEFORE looking, then results:
1. "Closing spread is unbiased, residual SD ~12." RIGHT on bias (mean resid -0.12 +/- 0.17, every season within +/-0.5), WRONG on size: SD is 13.5 (12.5-13.9 by season), flat across spread size (12.9-14.4). Use 13.5 not 12 when turning a spread into a win prob.
2. "Rest/back-to-back costs ~2 pts but the market already prices it." MOSTLY RIGHT. Home on B2B vs rested away: raw margin -1.0, resid vs spread -1.01 +/- 0.50 (n=720, 2 SE, one of 5 subgroups, so noise-level). Away B2B/home rested: resid -0.08 +/- 0.45. Neither B2B: -0.03. Home 3+ days rest vs away B2B: +1.6 +/- 0.84 (n=233, unclear). Verdict: unclear/noise, the spread already contains rest.
3. "Heavy favourites (10+) win more than a plain normal(spread) says." UNCLEAR: train (<=2024-25) 86.5% vs 83.5% implied (+3.0, ~2.5 SE) but test (2025-26 on) 84.9% vs 84.6% (+0.3). Did not hold out of time, treat as noise (a real moneyline is steeper than my normal anyway).
4. "Home court is shrinking." RIGHT but market sees it: mean home margin 2.5 (22-23) -> 1.25 (26-27, n=425); spread-implied 2.2 -> 1.5. Home win % 54-58 -> 50.8 this season.
5. "Elo + rest model could add to the market." WRONG. Out-of-time (train <=2024-25, test 1,655 games 2025-26+): log loss market(spread) 0.5807, spread logistic 0.5807, Elo only 0.6102 (+0.029 worse, CI +0.019..+0.041), Elo+B2B 0.6113, spread+Elo+B2B 0.5814 (+0.0007, CI -0.0016..+0.0031). Base rate 0.6897. Brier: market 0.1989, Elo 0.2111.
Who was more correct: the market, clearly (0.03 log loss). NBA spread is nearly the whole answer; my team-strength + rest add nothing on top. Verdict: DEAD as a model addition; KEEP spread-as-feature in nba_wp (already in), and use SD 13.5 when converting spread to prob. In-game ratings freshness is not an issue for NBA since the live model takes the closing spread as input.
Next NBA items: in-game score/time calibration against Kalshi live prices (needs logged Kalshi NBA quotes; none in repo yet), star-injury effect on spread vs result (needs injury feed). Next sport: hockey.

## 2026-12-22 ~02:30 PT — Hourly cycle 2: NHL learn-the-game (wp/nhl_fetch.py, wp/nhl_learn.py; 7,149 regular-season games 2021-22..2026-27 from sportsdataverse schedules, plus period scores for a random 729 games from 2024-25 on)
Health: live_soccer running (51004388185 in progress, chaining), scan green (last success 03:56Z). Nothing to fix.
Caveat up front: the repo has NO NHL closing odds and only 10 logged Kalshi NHL quotes (one game), so "market vs guess" is not testable for hockey yet. Guesses are graded against real results only.
Guesses written BEFORE looking, then results:
1. "Home team wins ~54%." CLOSE/RIGHT-ish: 52.0-56.2% by season, 52.2% in 2025-26, 52.0% this season (n=589). Home edge is smaller than my guess and shrinking, same as NBA.
2. "Second night of a back-to-back costs ~3 pts after Elo; away B2B worst." UNCLEAR/NOISE. 2025-26+ test: home B2B vs rested away: -2.9 +/- 4.8 pts vs Elo (n=110); away B2B vs rested home: home won +8.0 +/- 2.9 pts more than Elo says (n=278, direction right, ~2.8 SE, one of four subgroups); logistic B2B terms add log loss CI -0.0057..+0.0019 (crosses 0). Not kept.
3. "Elo (with HFA, 60% season carry-over) beats base rate by ~0.01 log loss; NHL is high parity, few games above 65%." RIGHT on parity, WEAK on gain. Out-of-time (train <=2024-25, test 1,901 games): base 0.6930, Elo 0.6844 (-0.0086, CI -0.0166..+0.0002, barely). Elo overconfident at the top: p>=0.6 said 65.5%, hit 61.1% (n=509). 14.5% of games have a >=65% favourite. Lesson: hockey ratings should be shrunk toward 50% (coef 0.73 on Elo/100 vs 1.0 implied). Verdict: Elo is a tiny signal, not a model to bet; shrink if used.
4. "Lead holding: up 1 after P2 wins ~75%, up 2 ~90%, up 3 ~98%; up 1 after P1 ~63%." MOSTLY RIGHT. Measured (n=729): up1 after P1 66.2% (320), up2 78.5% (130), up3 89.7% (29); up1 after P2 76.7% (258), up2 90.2% (184), up3 94.0% (84). The 98% guess for a 3-goal lead was WRONG (94%, thin tail: 3-goal leads blow ~6%). Only Kalshi quote we have: leader by 1 early P2 (sec 1517 left) model 75.2%, mid 75.5%, in line with these table values (n=1 game, anecdote).
5. "Avg total ~6.1 goals, OT/SO ~23% of games, ~half decided by 1 goal." Totals 6.1-6.4 (RIGHT, rising to 6.3 now); OT/SO 22.1% (RIGHT); 1-goal games 38-43% (WRONG, I said ~50%; empty-net goals turn 1-goal games into 2-goal finals).
Who was more correct: no market comparison possible. Guess accuracy: 3 right, 1 mostly right, 1 unclear/noise, 1 wrong-ish. Verdict: nothing added to the model (Elo/B2B dead on this evidence); lead-holding table kept as reference numbers for the live NHL model sanity check (up1-after-P2 ~77%, up2 ~90%, up3 ~94%).
Next NHL items: pull NHL closing odds (none in public bulk sources found yet) or log Kalshi NHL quotes in games to grade the live model; goalie save% effect (goalie lines are in the raw json, fetch only 729 games for bandwidth, 2.4 MB each); ratings freshness for NHL live model. Next sport: football (NFL).

## 2026-12-22 ~03:30 PT — Hourly cycle 3: NFL learn-the-game (wp/nfl_learn.py; nflverse games.csv, 7,191 regular-season games 1999-2026 with closing spread; closing moneyline 2006+; test = 2023+, n=1,040)
Health: live_soccer running + chaining (run 51037762058 in progress), scan green (last success 10:57Z). Nothing to fix. No NFL game on today (Tuesday); no usable logged Kalshi NFL prices (6 live lines in live_log), so "market" = closing moneyline/spread.
Guesses written BEFORE looking, then results:
1. "Closing spread is unbiased, residual SD ~13.5, same at every spread size." RIGHT. Bias +0.08 / -0.05 / -0.20 / +0.41 (+/-0.25-0.45) by era; SD 13.4 -> 12.5 (shrinking lately); flat 13.0-13.3 across spread sizes.
2. "Home field has shrunk to ~1.5-2 pts since 2020 and the spread knows." RIGHT. Home margin 2.55 (2000s) -> 2.25 -> 1.29 (2020-22, empty stadiums) -> 1.98 (2023+); spread-implied 2.52 / 2.28 / 1.50 / 1.58. Home win % 57.1 -> 53.6. Market tracked it.
3. "Short rest and bye weeks are priced by the market (residual ~0)." MOSTLY RIGHT. Short-rest home/away +0.19 / +0.35 (+/-0.6); home off bye +0.37 +/-0.49; away off bye -0.87 +/-0.48 but by era -1.04, +0.42, -2.07 (unstable) = unclear/noise.
4. "Key numbers: margin of exactly 3 and 7 much more common than normal." RIGHT. 3: 15.0% vs 5.8% normal; 7: 9.1% vs 5.2%. (Matters for cover bets, not win prob.)
5. "Favourite win prob = normal(spread/13.5)." WRONG in a useful way. Favourites win MORE than that: spread 6-9 hit 74.6% vs 70.7% normal (market ML 74.3%); 9-13 82.5 vs 78.5 (mkt 81.3); 13+ 89.7 vs 86.4 (mkt 88.2). SD fitted on train (<=2022) for win prob is 11.5, not 13.5 (fat tails: residual SD is wide but the middle is tight). Use SD ~11.5 to turn an NFL spread into a win prob. (NBA SD 13.5 conclusion stands; it was fitted on NBA.)
6. "Market ML beats my spread conversion beats Elo+rest." HALF RIGHT. Test log loss: market ML 0.6096, spread normal(13.5) 0.6110, spread normal(fitted 11.5) 0.6080 (market minus fitted +0.0016, CI -0.0008..+0.0039 = tie). Elo + rest on top of market: +0.0001 (CI -0.0011..+0.0013) and +0.0005 (CI -0.0011..+0.0022) = nothing. Who was more correct: market and fitted-spread tied, my Elo/rest added zero. Elo/rest DEAD.
7. "Wind and cold push totals under; the line already knows." PARTLY WRONG. Wind >=15 mph totals land ~2.1 pts under the line vs other games, same in three eras (-2.08 +/-0.63, -2.25 +/-1.23, -2.42 +/-1.78), so the line does not fully adjust. Caveat: nflverse wind is the recorded game wind, not a pregame forecast, so some of this is forecast uncertainty/look-ahead. ~2 pts of 45 is about 1.5 pts of probability: tiny, and not a favourite/win-prob input. Cold <=32F: +1.2 +/-0.8 (noise). Domes +1.25 over (roughly the era's overall +0.7 over bias).
8. "Division games: underdogs cover more." WRONG/noise: favourite cover resid div -0.00 +/-0.25 vs non-div +0.20 +/-0.20.
9. "Starting-QB change costs ~2 pts beyond the spread." UNCLEAR: home QB changed -0.78 +/-0.62 (n=480), away QB changed -0.18 +/-0.63 (n=448); the line already moves for QB news.
Verdict: no model change kept except the unit conversion note (NFL spread -> win prob uses SD 11.5; the nfl_wp in-game model keeps spread as a feature and should be checked for the same fat-tail shape: open item). Elo, rest, QB-change, division = dead. Wind-under = small real totals effect, logged only.
Next NFL items: check nfl_wp calibration vs the fat-tail SD, injury/QB-out effect with real injury feeds, in-game score/time calibration vs Kalshi NFL quotes (none logged). Next sport: soccer (also build the pregame paper track with CLV).

## 2026-12-22 ~04:30 PT — Hourly cycle 4: soccer learn-the-game + pregame paper track with CLV (wp/soccer_learn.py, wp/soccer_pregame_track.py; 111,051 matches 2012-2026 with closing odds + HT scores; test = 2023-07+; 25 logged 12-20 games with Kalshi live prices)
Health: live_soccer running + chaining (51037762058), scan green (last success 10:57Z). Nothing to fix.
Pregame paper track (new, wp/soccer_pregame_track.py -> wp/soccer_pregame_track.json): first pregame Kalshi quote vs last pregame quote (kickoff) vs result, from soccer_log.jsonl. 24 finished games, 144 sides, ONE slate (12-20, log has almost nothing after), so tiny. Entry->close gap ~4.8 h on average. Brier: model 0.1621, Kalshi mid at entry 0.1484, mid at kickoff 0.1466 (market better, and it improved slightly by kickoff). Short-priced sides (ask 0.65-0.95, n=54, one per-game best 24): hit 87.0% vs mean ask 76.2% (model said 73.3%); CLV close mid minus entry ask = -0.0024 +/- 0.0019 (the price barely moves; ask vs mid costs the spread). The 87% hit is one slate, SE ~7 pts: lucky/unclear, NOT evidence of an edge. Model-minus-ask buckets all hit ~87%, so the model's disagreement with Kalshi carried no information here (22 sides where model < ask by 3+ pts hit 86% vs ask 79%: model too low). Needs more days; the script reruns on the log as it grows. Also 3 closed picks in soccer_state are pregame (2 LOSS, 1 CUT), so pregame picks do now exist.
Guesses written BEFORE looking, then results:
1. "HT leader by 1 wins ~72/draws 19/loses 9; by 2 wins ~93%." WRONG (too optimistic). Measured n=47,414: lead-1 wins 67.4 / draws 22.2 / loses 10.4; lead-2 90.2 / 7.2 / 2.5; lead-3 97.9%. Leads are less safe than my gut, a 1-goal HT lead blows (draw or loss) a third of the time.
2. "Closing draw price calibrated within 1 pt; draws slightly underpriced at 28%+." MOSTLY RIGHT on calibration, WRONG on the draw-heavy end. Within ~1 pt everywhere in test; the 27-30% bucket +1.1 +/- 0.5 (train +0.3) and 30%+ bucket 0.0 +/- 0.8 test (train +1.1): did not hold out of time. Low-draw-price sides (<20%) are slightly OVERpriced (-1.7 train, -0.7 test +/-0.7). Market ok, noise.
3. "Favourite (closing >=65%) trailing by 1 at HT wins ~22%, avoids defeat ~42%." WRONG, big. n=1,261: wins 34.8%, not-lose 64.9% (pregame mean 72%). Favourites trailing a goal at the break come back far more than intuition; a down-1 favourite is still ~65% not-lose. Level at HT: win 64.5%, not-lose 90.3%; up 1: 87.9% / 98.0%. This is the main takeaway for live NOT-LOSE entries on favourites: the price of a trailing favourite should stay high.
4. "~55% of goals come in the 2nd half." RIGHT (55.9%).
5. "HT lead adds info beyond closing price." Trivially RIGHT: out-of-time log loss 0.6205 -> 0.4925 (gain 0.128 +/- 0.006), logged for size only, not a model claim.
6. "Kalshi live price beats my live model late; model better early." WRONG on the early half: the market was better in every minute bucket (Brier model/market: 0-30 .1616/.1457, 30-46 .1431/.1334, 46-60 .1479/.1385, 60-75 .1291/.1171, 75-95 .0756/.0632). Game-clustered model-minus-market Brier +0.0118, CI +0.0029..+0.0210 (25 games, ONE day, 12-20). Calibration after min 60: model said 0.82 -> 69% actual (n=407), 0.18 -> 31%, market 0.81 -> 74%, 0.19 -> 26%. The live model looks overconfident in the 10-30% / 70-90% range, which are exactly the short-priced sides we trade. One day = not a verdict and NOT tuned on (that would be peeking); needs the same test on later logged days, then a held-out shrink-toward-market fit.
Who was more correct: the market, on both pregame (0.1466 vs 0.1621 Brier) and live (CI excludes 0), though one slate. My guesses: 2 right/mostly right, 3 wrong, 1 trivial. Verdict: no model change kept (nothing validated out of time). Open flag: live model overconfidence late-game.
Next soccer items: rerun soccer_pregame_track.py and the live Brier test as more days log (soccer log only has 12-20 + a bit of 12-21: check why the log is sparse on 12-21/22 and that live_soccer commits every logged slate), draw-proneness for NOT-LOSE tiers, ratings freshness for the 5 big leagues. Next sport: NBA (rotation restarts).

## 2026-12-22 ~05:40 PT — Hourly cycle 5: NBA in-game learn-the-game (wp/nba_ingame_learn.py, wp/nba_ingame_fit.py; sportsdataverse pbp, 6,597 reg-season games 2021-22..2026-27, snapshots at end Q1, HT, end Q3, 6 and 3 min left; train <=2024-25, test 2025-26+ = 1,665 games)
Health: live_soccer running + chaining (51037762058), scan green (last success 10:57Z). Nothing to fix. No Kalshi NBA live quotes in repo, so "market" is not testable in-game; graded vs real results only.
Guesses written BEFORE looking:
1. "Up 10 at HT wins ~80%, up 20 at HT ~97%." RIGHT. Lead 10-14 at HT: 81.6% (n=1374); 20-29: 97.0% (n=531); 15-19: 88.6%; 5-9: 69.5%; 1-4: 58.4%.
2. "Up 10 entering Q4 ~85%, up 15 ~94%." WRONG, too cautious: 10-14 = 90.3%, 15-19 = 96.4%, 20+ = 99.7%.
3. "Down 10 with 6 min left wins ~7%." MOSTLY RIGHT: 10-14 lead holds 95.0% (comeback 5%), 15+ holds 99.3%+. Up 5-9 with 6 left: 83.8%; up 5-9 with 3 left: 94.3%; up 1-4 with 3 left: only 70.9%.
4. "Random walk, Phi((lead + spread*frac_left)/(13.5*sqrt(frac_left))), is calibrated." WRONG. Best sigma on train is ~17-18, not 13.5 (OOT log loss at end Q1 0.5712 -> 0.5597, HT 0.4831 -> 0.4702, Q3 0.3795 -> 0.3639). Early leads are weaker evidence than a pure random walk says.
5. "Pregame spread still adds info late." RIGHT. Log-loss value of spread over lead alone (OOT, game bootstrap): end Q1 0.070 (CI .059-.084), HT 0.042 (.032-.050), end Q3 0.018 (.012-.024).
Extra: free-parameter probit (lead weight vs spread weight) says the spread is worth ~1.7x what the plain random walk gives it relative to the lead, i.e. an early lead is ~60% as predictive as a pure random walk implies (mean reversion: starters rest, teams slow down when ahead, plain luck). OOT gain over the sigma-fitted random walk: Q1 0.0103 (CI .0043..0.0173), HT 0.0069 (.0016..0.0114), Q3 0.0043 (.0009..0.0082), 6 min 0.0024 (-.0002..0.0050), 3 min 0.0001 (CI crosses 0). Real but small, early/mid game only; late game the plain random walk is already fine.
Who was more correct: no market in-game comparison possible. My guesses: 2 right, 1 mostly right, 2 wrong. Verdict: nothing changed in nba_wp (it is a GBM with spread as a feature and should already capture the lead shrink; open item: check its OOT calibration at end Q1/HT against these numbers). Reference table above kept for sanity checks of live NBA prices.
Next NBA items: compare nba_wp predictions to these measured lead-vs-time rates (needs the model run on the same snapshots), log Kalshi NBA live quotes in a game window, star-injury effect. Next sport: hockey.

## 2026-12-22 ~06:30 PT — Hourly cycle 6: NHL goalies + Elo shrink re-test (wp/nhl_goalie_fetch.py, wp/nhl_goalie_learn.py; all 3,213 finished regular-season games 2024-25..2026-27 with starting goalies from sportsdataverse raw json; train = 2024-25 (1,312), test = 2025-26+ (1,901))
Health: live_soccer running + chaining (51072460720 in progress), scan green (last success 10:57Z). Nothing to fix. Still no NHL closing odds in repo, so graded vs real results and vs Elo only (no market comparison possible).
Guesses written BEFORE looking, then results:
1. "Goalie SV% is mostly luck: split-half (odd vs even starts) correlation ~0.15-0.25." WRONG, it is even more noise: r = +0.011 across 73 goalies with 30+ starts (SD of SV% 0.012 is about what pure shot luck gives). One season of save% says almost nothing about the next half.
2. "+.010 SV% goalie edge ~ +2 pts but <0.002 log loss beyond Elo." RIGHT on size: coefficient on shrunk prior-SV% difference is -0.011 (zero), OOT gain over Elo +0.0000 (CI -0.0002..+0.0002). By goalie-edge quintile, actual minus Elo-expected is -4.1/-5.1/-2.6/-4.5/-5.1 pts: flat, no slope. Goalie SV% history = DEAD as a pregame input.
3. "Backup goalie costs 3-4 pts, mostly B2B." WRONG/noise. Home backup -1.4 +/- 2.7 pts, away backup -2.9 +/- 2.4 (wrong sign: home won less than Elo when AWAY had the backup). Adding backup flags makes OOT log loss worse by 0.0017 (CI -0.0035..+0.0002). The line-up change is already in how good the team looks, or the usual starter is just not that much better than the backup.
4. "Elo shrunk toward 50% beats raw Elo by ~0.002." WRONG, reversed: raw Elo 0.6840 vs shrunk 0.6862 (shrunk worse by 0.0022, CI 0.0009..0.0035). The cycle-2 'shrink to 0.73' idea does NOT hold out of time; the fitted slope moved to 0.58 on this train window and hurt. Retract: do not shrink hockey Elo. (Also note both sit near base-rate 0.6957, so hockey Elo is a thin signal either way.)
5. "Backup starts ~20% of games, ~half on B2B second nights." HALF RIGHT. Backup starts 17% home / 22% away. Second night of a B2B: home team starts a backup 36% of the time vs 15% when rested (2.4x), so rest matters via the goalie, but it still did not show up as a result effect (see 3).
Other: home win in the test window ran ~4.5 pts BELOW what Elo+HFA(35) expects (Elo expected ~0.56, actual ~0.52): the HFA constant is too high for 2025-26+; home edge in hockey is now ~52%. That shift is what hurts calibration, not goalies.
Who was more correct: no market. My guesses: 2 right/half right, 3 wrong. Verdict: goalie SV%, backup flag, Elo shrink all DEAD. Useful fact kept: hockey home-ice is ~52% now, and a rested/raw Elo with HFA ~35 over-gives the home team ~4 pts; if the hockey live model uses an HFA prior, lower it.
Next NHL items: pull NHL closing odds (still missing) or log Kalshi NHL quotes in a game window; check nhl_wp calibration against the lead table (up1 after P2 77%, up2 90%, up3 94%); re-fit HFA on the latest two seasons. Next sport: football (NFL), then soccer (check soccer_log growth, rerun pregame track + live Brier test, late-game overconfidence flag).

## 2026-12-22 ~08:15 PT — Hourly cycle 7: NFL in-game calibration (wp/nfl_ingame_learn.py, workflow nfl_ingame; nflverse pbp 1999-2026, nfl_wp refit on <=2022, test 2023+)
Guesses written BEFORE running (results appended below once the run finishes):
1. Home up 7 at HT wins ~72%; up 14 at HT ~88%.
2. With 5 min left: leader by 1-3 wins ~68%, by 4-7 ~80%, by 8-14 ~93%.
3. With 2 min left: leader by 1-3 ~78%, by 4-7 ~90%.
4. nfl_wp (uses spread) is within +/-0.003 log loss of nflfastR wp (tie), and beats a plain normal(spread, lead) with sigma 11.6 early (3600-1800 s) but ties it late.
5. nfl_wp is overconfident at 70-90% (same fat-tail pattern seen in NBA/soccer).
Health: live_soccer running + chaining (51072460720), scan green (last success 10:57Z). Nothing to fix. No NFL game today, no Kalshi NFL quotes logged, so "market" = nflfastR wp (a public reference model, not Kalshi) + real results.
RESULTS (one snapshot per game at first play <=T sec left, 1,037 reg-season games 2023-26; wp/nfl_ingame_learn.py):
1. Up 7 at HT: RIGHT (4-7 lead 74.7%, guess 72); up 8-14 at HT 86.5% (guess 88, right).
2. 5 min left: RIGHT for 1-3 (67.1% vs 68) and 4-7 (82.6% vs 80); 8-14 was 96.6% (guess 93, a bit low).
3. 2 min left: WRONG, too confident. Home lead 1-3: 65.9% (guess 78); 4-7: 81.1% (guess 90). One-score leads with 2 min left are NOT safe (n~90-130, SE ~4 pts, but way off). 8-14: 99.1%.
4. nfl_wp vs nflfastR vs plain normal(spread, lead): WRONG both ways. Log loss ours minus nflfastR: 30 min -0.0216 (CI -0.038..-0.005, ours better), 15 min +0.002 (tie), 5 min +0.002 (tie), 2 min +0.009 (CI +0.001..+0.018, fastR better). Plain normal random walk is awful late (5 min: ours better by 0.069, 2 min by 0.169; it says 95-99% for one-score leads) and only ties early. Unlike NBA, NFL scoring comes in 3/7 chunks with possession, so a random walk fails late. Whole-game test plays: ours 0.4688 vs nflfastR 0.4877 (-0.0189, CI -0.032..-0.004): ours better overall because of the spread feature early (first half, 0.561 vs 0.601) but nflfastR is better in the last 15 min (0.262 vs 0.273 last 5 min; 0.343 vs 0.351 5-15 min).
5. Overconfident at 70-97%: RIGHT on all plays. Model <=2022: 0.80-0.90 side said 0.849, hit 0.823; 0.90-0.97 said 0.937, hit 0.907 (nflfastR 0.849->0.860, 0.936->0.943). Snapshot decile (0.7-0.9] at 2 min: said 0.80, hit 0.74 (n=90). Play-level n is huge but clustered by game (1,037 games), treat as ~1-2 pt precision.
Fix attempt (out of time, wp/nfl_calib_oot.py): model <=2019, Platt (logit slope) fit on 2020-22 (slope 0.777), test 2023+: log loss 0.4727 -> 0.4713, diff -0.0014, game-clustered CI -0.0067..+0.0036 = NOISE, NOT kept (it fixed the 0.9+ bucket, 0.938->0.931 vs 0.897, but over-corrected the 0.6-0.8 buckets and hurt the last 5 min). Retraining on more recent seasons (<=2022 vs <=2019) did gain 0.0038, so fresh data helps more than a shrink; the live nfl_wp.joblib is already trained through the current season.
Who was more correct: nflfastR late (last 15 min, small), nfl_wp early (spread). Neither is Kalshi. My guesses: 3 right, 2 wrong. Verdict: nothing changed in the model (Platt = dead). Lesson kept: with ~2 min left a one-score (1-7 pt) lead wins only ~66-81%, so late NFL NOT-LOSE prices on one-score leaders should not be near 90%.
Next NFL items: late-game features (who gets the ball, 2-minute warning, timeouts) to close the 0.01 gap to nflfastR in the last 15 min; log Kalshi NFL quotes in a game window for a true market comparison; QB-out info. Next sport: soccer (rerun soccer_pregame_track.py and live Brier test on new logged days; check soccer_log growth).

## 2026-12-22 ~09:10 PT — Hourly cycle 8: soccer learn-the-game #2 (wp/soccer_learn2.py, wp/soccer_notlose_recal.py; 111,051 matches 2012-2026, devigged closing odds; test = 2023-07+)
Health: live_soccer running + chaining (51072460720), scan green (last success 10:57Z). Nothing to fix. soccer_log is still sparse on 12-21/22 (157 + 39 rows) only because almost nothing is on (holiday break; the run logged `live 0, pre 0-1` for hours, one pregame Braga game), not a bug. So no new days to rerun the live Brier / pregame CLV tests; they wait for the weekend slate.
Guesses written BEFORE running:
1. "Home win rate 2023-07+ is ~2 pts below 2012-19 and the market tracks it." HALF RIGHT: home win 44.3% (2012-19) -> 41.1% (covid) -> 43.4% (2023-07+), only ~-0.9 pt, not -2. Market mean pH was within 0.5 pt of actual in every period: the market already tracks home edge. Nothing to fix.
2. "Not-lose tier calibrated within 1 pt, short prices slightly underpriced." RIGHT on direction, WRONG on size: heavy favourites' not-lose is underpriced by the devigged closing line. 0.90-0.95 bucket: implied 92.2%, actual 93.8% train (+1.6 +/-0.4), 95.4% test (+3.2 +/-0.6); 0.85-0.90 +1.5 +/-0.7 test; 0.70-0.80 +1.4 +/-0.4 test; 0.60-0.70 ~0. Out-of-time logit recal (slope 1.056, fit <2023-07): log-loss gain 0.0004 (CI 0.0002..0.0006), on sides >=0.80 0.0010 (CI 0.0005..0.0015). Real but tiny: the market is almost perfectly calibrated, short-priced not-lose sides are worth ~1-3 pts more than the devigged price says. CAVEAT: devigged sharp closing odds, NOT Kalshi prices (Kalshi spread/fees eat 1-3 pts; no Kalshi history beyond one slate).
3. "HT leader by 1 not-loses ~91% home / ~85% away." RIGHT-ish: 91.6% home (n=26,544), 87.0% away (n=20,870). Conditional on the leader's pregame win prob: <30% -> ~80% not-lose, 30-50% -> 90-91%, >50% -> ~96% (home or away alike). So who leads matters more than where; the pregame price still carries most of the info at HT.
4. "Trailer scores more in the 2nd half than the leader (+0.15)." WRONG, opposite sign: leader scores 0.81, trailer 0.73 (trailer-leader -0.077 +/-0.005; lead 1: -0.028 +/-0.006, lead 2: -0.170 +/-0.012). Better teams lead, and leaders keep scoring on a stretched game; there is no "trailer pushes harder and scores" effect in aggregate.
5. "0-0 at HT ends a draw ~47%, 1-1 ~45%." WRONG (too draw-heavy): 0-0 draws 38.4% (home 35.6, away 26.0), 1-1 draws 36.8%, 2-2 37.2%. A level game at the break is far from a locked draw; ~2 in 3 get decided in the 2nd half.
Who was more correct: the market (home edge, calibration), except heavy-favourite not-lose which it under-rates by 1-3 pts (consistent in train and test). My guesses: 1 right-ish, 1 half, 1 right-direction, 2 wrong.
Verdict: no code change. Kept as a note: if devigged odds are used as a pregame prior for not-lose >=0.80, apply logit slope ~1.06 (tiny). Dead: "trailers score more", "level HT = draw". Useful: draws at a level HT are ~37-38%, a 1-goal HT lead blows ~9-13% (not-lose 87-92%).
Next soccer items: when the weekend slate logs, rerun soccer_pregame_track.py + live Brier test on the new days (check whether Kalshi short-priced not-lose really underprices vs result, the thing guess 2 hints at); ratings freshness for the big 5; draw-proneness by league. Next sport: NBA (rotation restarts): live nba_wp calibration vs the cycle-5 lead tables, star-injury effect.

## 2026-12-22 ~09:50 PT — Hourly cycle 9: NBA nba_wp recipe vs plain probit, out of time (wp/nba_gbm_oot.py, workflow nba_gbm; 3.12M plays, 6,597 reg-season games; GBM retrained with the multi.py recipe on seasons <=2025 (also <=2024), test = 1,665 games 2025-26+, one snapshot per game at end Q1/HT/end Q3/6 min/3 min)
Health: live_soccer running + chaining (51112665979), scan had a 6 h gap (GitHub dropped scheduled runs, last 10:57Z) so I dispatched it: green (51119607400). Nothing broken.
Guesses written BEFORE running:
1. "GBM with spread ties the fitted probit (within +/-0.003 log loss) at every snapshot." WRONG: probit is better mid-game. Free 4-param probit (fit <=2025) vs GBM (game-clustered CI): end Q1 gbm-minus-probit +0.0081 (-0.0001..+0.0170), HT +0.0191 (+0.0084..+0.0315), end Q3 +0.0104 (+0.0003..+0.0196), 6 min +0.0079 (-0.0003..+0.0152), 3 min +0.0029 (-0.0033..+0.0076 tie). vs the 1-parameter random walk (sigma fitted 18.3): GBM +0.0122 at HT (-0.0007..+0.0269), ties elsewhere.
2. "GBM is calibrated within 2 pts in every bucket." WRONG: sides it prices 35-50% win 47.4% (said 42.3%, n=737); 0-5% said 0.8% actual 1.6%; 0.1-0.2 said 15.0 actual 17.6. Underrates the home/underdog side in the middle; the plain random walk has the same 35-50% miss (0.427 vs 0.474), so it is probably a shift in home win rate in 2025-26+ rather than the model form (probit's free home term absorbs it). Big buckets 0.8+ are fine (0.847/0.847, 0.928/0.909).
3. "One more recent season of training changes log loss by <0.002." WRONG: GBM trained through 2025 beats the one trained through 2024 by 0.004-0.007 at every snapshot (3 min: -0.0068, CI -0.0143..-0.0010). Fresh data matters, same lesson as NFL.
4. "Late game (3-6 min left) the GBM adds nothing over a random walk." RIGHT: 3 min +0.0028 (-0.0043..+0.0082), 6 min +0.0055 (-0.0032..+0.0128).
Lead table sanity (test, leader's win rate; GBM said): HT up 10-14 82.4% (GBM 81.1); up 15-19 90.3% (91.4); Q3 up 10-14 90.1% (90.8); 6 min up 5-9 84.5% (83.7); 3 min up 1-4 69.1% (70.5), up 5-9 94.2% (GBM 90.4, a bit unsure late), 10+ 100% in this window. The GBM tracks the real lead-vs-time rates within ~2 pts almost everywhere, so the cycle-5 reference table stands for sanity checks.
Who was more correct: no Kalshi NBA quotes in the repo, so graded on results only: simple probit > GBM recipe by ~0.01-0.02 log loss in the first three quarters (CI above 0 at HT and Q3), tie late. Caveat: this is a replica of the nba_wp recipe on 2022-2025 data, not the live joblib (that one is trained on its own window and I cannot score it out of time).
Verdict: GBM-over-probit = DEAD as an assumed upgrade; probit (free params fit <=2025: a=0.154, w=0.259, s=3.017, h=-0.064 on lead, spread*frac, frac) is a SHADOW candidate, not wired into live.py (no market comparison, home-win shift could be the whole gain). Next: wire a shadow p_probit column next to wp in live_log for NBA game nights, refit on the latest season each month, and re-test vs Kalshi live NBA mids when logged.
Next sport: hockey (check nhl_wp vs lead table, lower HFA prior to ~52%, pull NHL closing odds or log Kalshi NHL quotes).

## 2026-12-22 ~10:15 PT — Jacob (awake) asked: keep perfecting NBA + NFL, learn THIS season's teams and players. Built season knowledge docs + two out-of-time tests
Data note: the sandbox CAN pull GitHub release assets (sportsdataverse ESPN player/team box scores, nflverse pbp/stats/injuries, nfldata games.csv with spread_line + total_line) — no workflow needed for these.
New: wp/nba_season_knowledge.py -> docs/KNOWLEDGE_NBA.md + wp/nba_knowledge.json (all 30 teams: ORtg/DRtg/net/pace/four factors/3PAr, last-10 margin, top-9 rotation with mpg, per-game stats, box game-score per 36, and regulars missing from their last game; through 12-21). wp/nfl_season_knowledge.py -> docs/KNOWLEDGE_NFL.md + wp/nfl_knowledge.json (all teams: off/def EPA/play, pass/run split, neutral pass rate, sack%, plays/g; QB table with EPA/dropback, CPOE, sack%, INT%; week-15 Out/Doubtful list). Re-run both to refresh.
Guesses written BEFORE running:
NBA 1. "Knowing which rotation players are OUT (minutes lost x player box quality) improves a rating-based home-win model out of time." 2. "Early-season-carry shrink k ~10-15 games is about right."
NFL 3. "Rolling EPA team ratings contain nothing the closing spread misses (resid ~ 0)." 4. "Starting-QB quality (shrunk EPA/dropback) explains none of the spread residual." 5. "Recent form (last 4) adds nothing beyond the line." 6. "Combined team pace + efficiency does not explain total-vs-line residual."
RESULTS (train <= 2024-25 / 2018-22, test 2025-26+ / 2023-26, game-bootstrap CIs):
1. NBA availability: UNCLEAR, leaning right. Rating-only log loss 0.6065 vs +availability 0.6024 (gain 0.0041, CI -0.0017..+0.0096, n=1,509 test games), Brier 0.2086 -> 0.2069. Positive sign, CI crosses 0 => NOT kept. Looks tiny anyway; caveat: 'out' = rotation player who did not play (proxy for the late injury report, includes some in-game injuries = slight look-ahead). Needs the real pregame inactive list to settle.
2. NBA shrink: RIGHT, k=10 games of prior (0.7 x last season's avg margin) minimised train log loss (k=5 .6253, 10 .6247, 15 .6248, 25 .6261, 40 .6289). Margin-rating diff coefficient 0.126 logit per point, home intercept +0.25 (home ~ 57% at equal rating... base home win 54.4% in test).
3. NFL EPA rating vs spread: RIGHT. rd beta -1.7 in train but OOT MSE gain -0.43 (CI -0.85..-0.04) = WORSE than ignoring it. Market already contains team EPA.
4. NFL QB quality: RIGHT. beta ~0, OOT MSE gain -0.19 (CI -0.43..+0.05). Starter with <150 prior dropbacks: home QB +1.2 +/-1.2 pts vs spread, away QB +2.0 +/-1.3 = noise (n~100 each); the line prices inexperienced QBs.
5. NFL form: RIGHT. Last-4 vs line: gain -0.07 (CI -0.17..+0.03), season-to-date -0.33 (CI -0.67..-0.01, worse).
6. NFL totals: RIGHT. pace (plays) gain +0.05 (CI -0.03..+0.12), efficiency -0.21 (CI -1.1..+0.7): totals line already has it.
Who was more correct: the NFL market (spread + total) vs every public team/QB feature I can build from play-by-play: nothing beats the line out of time. NBA: injuries/availability maybe worth ~0.004 log loss, unproven.
Verdict: no model change kept. KEPT as reference: the two knowledge docs (this season's team profiles, rotations, QBs, injuries) for ball-knowledge reads of live games; use them to sanity check prices, not to fade the market. Dead: EPA-rating-vs-line, QB-EPA-vs-line, form-vs-line, pace-vs-total.
Next NBA items: get the real pregame inactive list (ESPN injuries/depth via workflow) to settle availability; pull NBA closing spreads (sportsdataverse pbp home_team_spread) to compare ratings to the market directly; star-minutes dependence (team net with/without top player). Next NFL items: actual injury-report-out effect by position on resid vs line (inj.csv, position-level: QB/OL/CB), weather-total effect already found small; in-game late-game gap to nflfastR (cycle 7).

## 2026-12-22 ~10:40 PT — Hourly cycle 10: NHL lead-holding by clock vs live nhl_wp (wp/nhl_lead_oot.py, workflow nhl_lead; all 3,213 finished reg-season games 2024-25..2026-27, full goal timelines from sportsdataverse raw json; table fit on 2024-25, test = 1,901 games 2025-26+)
Health: live_soccer running + chaining, scan green (last 17:12Z). Nothing to fix. No NHL closing odds / Kalshi NHL history in repo, so graded vs real results only. Jacob (12/22): "just be right, no edge needed, learn ball" = the scoring rule for all of this.
Guesses written BEFORE running (in the script header):
1. Leader by 1 wins 82% at 10 min left, 87% at 5, 92% at 2; up 2 at 10 min ~95%. RIGHT: 82.2 / 87.0 / 91.3 (+/-2); up 2 at 10 min 95.4. Up 2 at 5 min 98.1, at 2 min 99.4; up 3 at 5 min 99.5.
2. Tied at 10 min: home ~52%, ~45% reach OT/SO. HALF: home 49.5% (noise, ~50% every snapshot), but 55.9% reach OT/SO (WRONG, higher). Tied with 5 min left: 73% go to OT/SO; with 2 min left 88%. A tie late is mostly a coin flip decided in OT/SO.
3. nhl_wp within 2 pts everywhere except up-1 after P1. MOSTLY RIGHT: P2/10-min rows match to <1 pt. Overconfident a bit early up 2 after P1 (said 82.9, actual 78.7, ~2 SE) and late up 1 (5 min said 88.5 vs 86.1; 2 min said 93.1 vs 90.3, ~2 SE). Note nhl_wp's training window is unknown so this is a calibration check, not strictly out of time for it.
4. Home leaders hold like away leaders. WRONG: up 1 home leader holds more: end P2 79.3 vs 72.3, 10 min 84.7 vs 79.3, 5 min 89.6 vs 84.0, 2 min 93.2 vs 89.1 (each gap ~4-7 pts, SE ~4-5 each, same direction at all four clocks, but the four rows share the same games). Up 2: no gap. nhl_wp has no home term so it treats them the same. Treat as a likely real ~3-5 pt home edge for 1-goal leads; not yet validated out of time.
5. A 2024-25 table does NOT beat nhl_wp by >0.003 out of time. RIGHT: table minus wp = +0.0015 (P1), +0.0038 (P2, CI +0.0004..+0.0072, table worse), +0.0021, +0.0003, -0.0001 (all CIs cross 0 but P2). nhl_wp is already about as good as a table fit on the data.
6. Trailer by 1 with 2 min left ties-or-wins ~13%. WRONG, lower: 8.7% (n=1,090).
Who was more correct: nhl_wp (no real market data here). Guesses: 3 right/mostly right, 1 half, 2 wrong.
Verdict: no model change. Kept as reference: lead tables above (up 1 at 2 min is ~91%, NOT 95+; up 2 at 5 min ~98%). Not wired: home-leader bump (unvalidated). Dead: "trailer by 1 ties ~13%".
Next NHL items: validate the home-leader bump out of time (logit shift on a home-lead flag fit on 2024-25); pull NHL closing odds or log Kalshi NHL quotes; empty-net timing. Next sport: football (NFL), then soccer (weekend slate: rerun pregame track + live Brier).

## 2026-12-22 ~11:45 PT — Hourly cycle 11: NFL vs the CLOSING MARKET (wp/nfl_market_learn.py; nfldata games.csv closing spread + moneylines, nflverse injuries; train 2018-22, test 2023-26 reg season, 1,040 test games)
Health: live_soccer running (51112665979, in progress, chains on success), scan green (17:12Z). Nothing to fix. No NFL game on today; real closing prices exist in games.csv so this is a true market comparison.
Guesses written BEFORE running (script header):
1. Devigged closing moneyline ties normal(spread, sigma) on log loss; both calibrated within 2 pts. RIGHT: ML minus spread-normal +0.0012 (CI -0.0014..+0.0037), ML 0.6096 vs 0.6084, Brier 0.2103 vs 0.2098. Calibration within SE in every bucket (0.5-0.6: said 0.559 hit 0.597, +/-0.026, the only 1.5 SE miss). sigma (win-prob fit) 11.9. The market, in either form, is calibrated; spread is as good as moneyline.
2. Heavy favourites (p>=0.80) win 1-2 pts MORE than priced. WRONG/NOISE: test said 0.850 hit 0.881 (n=109) but train said 0.849 hit 0.832 (n=131); pooled 0.849 vs 0.854. No bias in NFL (unlike soccer not-lose).
3. QB listed Out/Doubtful -> result vs spread ~0. RIGHT: home QB out -0.46 +/-1.56 (n=78), away QB out +1.85 +/-1.53 (n=74) = noise, the line prices it.
4. OL/DL/CB Out-count differential has zero slope on result-minus-spread. RIGHT: OL -0.20 (CI -1.10..+0.70), DL +0.32 (-0.69..+1.23), CB -0.57 (-1.59..+0.43). Market holds the injury report.
5. Short rest / bye vs opponent ~0 vs line. HALF: home short +0.34 +/-1.5, away short +1.0 +/-1.5, home bye +0.8 +/-1.0 fine, but away team off a bye -2.06 +/-1.05 (2 SE) in test. Replication check: same flag in 2018-22 was +0.91 +/-1.04 = flips sign = NOISE (4 flags tested, one 2-SE hit expected by chance). Dead.
6. Exactly-3 margin ~8%, exactly-7 ~6%, vs normal ~3%. DIRECTION right, SIZE badly wrong: since 2018 (n=2,351) a final margin of exactly 3 happens 14.6% of games, 7 = 8.4%, 6 = 6.6%, 14 = 5.0%; normal around the spread says 5.5 / 5.0 / 5.1 / 3.5. Margin of 1 is only 4.7% (normal 5.6), 4 is 4.8. Favourite win rate by closing spread (SE ~3-4): -2.5 55.7% (n=235), -3 60.4% (n=336), -3.5 59.9% (n=247), -6.5 77.2%, -7 73.0%, -7.5 73.0%, -10 85.2% (n=54), -14 91.2% (n=34). Jump 2.5 -> 3 is ~+4.7 pts; 3 vs 3.5 is the same. Home dogs cover 46.6% (n=421), home favs 49.8% (n=619): no real ATS edge.
Who was more correct: the market. Spread and moneyline equal, calibrated, and no public injury/rest/QB info I built beats them out of time. Guesses: 3 right, 1 half, 1 direction-right/size-wrong, 1 wrong.
Verdict: no model change (nothing validated). Kept as reference for ball knowledge: NFL margins pile up on 3 (14.6%) and 7 (8.4%), so a field goal decides about 1 in 7 games and "up 3 late" is not "up 3.5"; the 2.5-vs-3 line is worth ~4-5 pts of win probability. Dead: heavy-fav NFL bias, bye/short-rest fades, injury-count fades.
Next NFL items: the late-game gap to nflfastR (last 15 min, ~0.01 log loss): add possession/timeouts/2-min features; model the margin distribution as a mixture on key numbers (3/7) and test whether it beats normal for live not-lose near one score, out of time. Next sport: soccer (weekend slate may have logged: rerun soccer_pregame_track.py + live Brier), then NBA.

## 2026-12-22 ~12:30 PT — Hourly cycle 12: soccer learn-the-game #3 (wp/soccer_learn3.py; 111k matches 2012-2026, devigged closing odds incl. Over/Under 2.5; test = 2023-07+)
Health: live_soccer running (51150893282, started 19:36Z, chains on success), scan green (20:06Z). Nothing to fix. soccer_log still only 30 games / 24 gradable (holiday lull, no new days since cycle 8), so pregame track unchanged: short-priced (n=54 sides, 24 games) hit 87.0% vs mean ask 76.2%, CLV (close mid - entry ask) -0.002 +/-0.002 = flat; Kalshi mid Brier 0.1484 vs model 0.1621 (market better, n tiny). Wait for the weekend slate.
Guesses written BEFORE running (script header):
1. Closing Over 2.5 calibrated within 1 pt. HALF: train yes (0.491 vs 0.493); test (2023-07+) the market UNDERprices overs: said 0.516, hit 0.526 (+1.0 +/-0.3), and the 65%+ over bucket said 0.695 hit 0.728 (+3.3 +/-1.0). By season actual-minus-market: 2023 +1.6, 2024 +0.2, 2025 +1.0, 2026 +1.3 (SE 0.6-0.9). Goals/game rose 2.64-2.66 (2019-22) -> 2.69-2.80 (2023+), 2.94 so far in 2026-27 (small n).
2. Totals ~Poisson given the market mean (solve lam from P(over 2.5)). RIGHT within 1 pt: P(0-1 goals) Poisson 25.5% vs actual 25.0%; 0 goals 7.1/7.3; 5+ 14.3/13.7. Slightly UNDER-dispersed, not over: var/mean of total goals 0.90-0.98 (lower at high totals). Use Poisson for goal-count questions, it is a little too fat-tailed, not too thin.
3. Draw prob calibrated within 1 pt per big-5 league. RIGHT on all-period (E0 -0.9, SP1 +0.2, I1 +0.2, F1 -0.2, D1 +0.7; no league beyond 1.3 except I2 +2.2 and SC2 -2.5). Test slices (n~300-550, SE ~2.3) bounce +/-3 = noise. Note fd data has no big-5 odds after 2023-24 (n=0), so test for big-5 is 2023-24 only.
4. Dec 20-Jan 5 congestion matches look like the rest. RIGHT: big-5 home win 43.5% vs 44.8% (diff -1.3 +/-1.6), goals 2.71 vs 2.76 (-0.06 +/-0.06); all leagues draw 25.7 vs 26.3, market tracked both (home mkt 0.433 act 0.429). No holiday effect to model.
5. Heavy-fav not-lose underpricing same for home and away favs. MIXED/NOISE: home 0.9-1.0 +1.6 train, +3.2 test; away +1.5 train, +1.4 test (+/-1.5); 0.8-0.9 away -0.6 train, +3.0 test. Big-5 only slices too small to say. The cycle-8 finding (+1-3 pts, test side stronger) stands for home favourites, away favourites unproven.
Out-of-time fix attempt: shift the Over 2.5 price by last season's bias, test 2024-26: log loss +0.00008 +/-0.00016 = NOISE, NOT kept (market catches up season to season, the lag is not predictable).
Who was more correct: the market, again (calibrated to ~1 pt almost everywhere); the one persistent miss is overs since 2023 (+1 pt) and high-total games (+3 pts), consistent with rising goal rates the closing line lags slightly. My guesses: 3 right, 1 half, 1 mixed.
Verdict: no model change. Kept as game knowledge: soccer goal totals are Poisson-ish with mild under-dispersion, no holiday effect, draw prices are fair in every major league, overs have been ~1 pt cheap since 2023. Dead: league-specific draw adjustments, holiday adjustment, adaptive over shift.
Next soccer items: weekend slate rerun (soccer_pregame_track.py + live Brier); ratings freshness for the big 5 (fd odds stop at 2023-24 for them, so pull a fresher source). Next sport: NBA (pull pregame inactive list / closing spreads to settle availability and ratings-vs-market).
## 2026-12-22 ~13:40 PT — Hourly cycle 13: NBA rest / back-to-back learn-the-game (wp/nba_rest_learn.py; sportsdataverse espn_nba_team_boxscores 2022-2027, 5,836 reg-season games with >=8 GP each side; train = through 2024-25 (n=4,418), test = 2025-26 + 2026-27 (n=1,418); rating = pre-game shrunk avg margin, prior 0.7 x last season, k=10)
Health: live_soccer running (51150893282, chains on success), scan green (20:06Z). Nothing to fix. No NBA closing spreads/Kalshi quotes in the repo or the box-score data, so graded on results vs the rating-only model, not vs the market.
Guesses written BEFORE running (script header):
1. B2B team (played yesterday) loses ~1.5 pts of margin vs rating-expected. DIRECTION RIGHT, SIZE WRONG (too small): -3.0 +/-0.4 pts train, -1.8 +/-0.8 test (pooled b2b_home minus b2b_away). Raw: home on B2B only -3.6 +/-0.6 train / -2.5 +/-1.2 test; away on B2B only (home margin) +2.5 +/-0.5 / +1.1 +/-1.2. ~ -2 to -3 pts is ~0.15-0.2 sd of a game = ~5-7 pts of win prob in an even game. Shrinking in test (3.0 -> 1.8, CI overlap) = maybe teams adapt / load management.
2. B2B hurts more on the road than at home. WRONG: same size both ways (home B2B -3.4, away B2B -2.3 train; -1.5 / -1.1 test).
3. Both on B2B cancels; 3-in-4 adds ~-0.5. RIGHT for both-B2B (net ~ +1 to +2 +/-1.3, ~cancel); 3-in-4 UNCLEAR/noise (-0.2/+0.5 train, -1.1/+1.0 test, SE ~1).
4. 3+ days rest vs 1 day ~0. UNCLEAR: home +1.5 +/-1.0 train, -1.6 +/-1.8 test (n 35 and 20 in test) = noise.
5. Home court ~+2.5 pts margin. WRONG (too high): +1.7..+1.9 pts conditional on rating (home win rate 54.5%, 2022-26 each 53.8-57.8%, 2026-27 so far 50.8% n=311 = noise). Matches cycle 9 (home win 54.4% in test).
6. Rest flags improve out-of-time margin MSE by >0.05 (CI>0). WRONG/UNPROVEN: all-flags gain +0.21 pts^2 (CI -2.3..+2.8); pooled B2B diff alone gain +0.49 (CI -1.8..+2.9), win-prob log-loss gain -0.0008 (CI -0.0051..+0.0034). Single-game margin noise (rmse ~13.9) swamps a 2-3 pt effect, so it shows in coefficients over 4k+ games but not as a measurable per-game log-loss gain.
Who was more correct: results only (no market). The coefficient says B2B is a real ~2-3 pt thing (t ~7 train, ~2.3 test); the market surely prices it (known factor), so no edge claim. My guesses: 1 right-direction/wrong-size, 2 wrong, 1 right, 1 half-noise, 1 unclear, 1 unproven.
Verdict: no model change kept (log-loss gain unproven out of time). Kept as game knowledge: second night of a B2B costs ~2 pts of margin (~5-6% win prob in a coin-flip), same home or away; both-tired cancels; home court ~+1.8 pts / 54-55% wins. Shadow candidate: -2 pts on B2B differential in the nba_wp pregame prior, not wired. Dead: "road B2B worse", "rest days past 1 matter".
Next NBA items: real pregame inactive list + closing spreads (needs a workflow/other source) to settle availability and compare rating+rest to the market directly; star-minutes dependence. Next sport: hockey (validate home-leader bump out of time; B2B for NHL with the same script pattern; log Kalshi NHL quotes), then football.
