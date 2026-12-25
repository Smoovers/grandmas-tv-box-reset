"""Tested rules shared by every list builder (all sports). Each line says where the evidence is. Read-only research code.
NBA (wp/nba_cross.py, fit <=2025, test 2026, 407 first-game-back rows): returning players (missed 5+ team games) over-run a last-10 average.
  first 3 games back: scale points x0.946, rebounds x0.926, assists x0.921, threes x0.95, minutes x0.914 (MSE gain CI excludes 0 for all four). Games 4-8 back run slightly ABOVE the average, so the factor stops after game 3."""
RETURN_FACTOR = {"min": 0.914, "pts": 0.946, "reb": 0.926, "ast": 0.921, "tpm": 0.95}
RETURN_GAP_GAMES = 5; RETURN_GAMES_AFFECTED = 3
HARD_CAP_P = 0.55        # a returning or questionable-return player is never listed above 55% on a prop
MAX_GAP_PTS = 15         # model-vs-market gap above this = the market knows something (lineup/role): no action
EWM_HALFLIFE = {"nba": 8, "default": 8}            # beats a last-10 average: pts 6.34 vs 6.44, reb 2.57 vs 2.63, ast 1.92 vs 1.96 RMSE (not CI-tested)
NEW_PLAYER_PRIOR_WEIGHT = {"nba": 3, "nfl_qb": 5}  # games of baseline blended into a player's own average (NBA <15 games, NFL QB <9 starts)
USE_USAGE_INPUTS = True                            # NBA points: FGA/FTA/3PA/TOV EWM, deviance -0.0117 [-0.0168,-0.0067]
DISMISSED = ["red-zone/goal-line usage (NFL TD)", "weather in TD/pass-TD models", "training history longer than ~2-3 yrs (NFL 1999 vs 2016, NBA 2022 vs 2024)", "opponent vs position", "team TD history / RZ pass rate for team TDs", "9 classic betting angles (none survive 9 tries)"]
def returning_factor(stat, games_back, gap_games):
    return RETURN_FACTOR.get(stat, 1.0) if gap_games >= RETURN_GAP_GAMES and games_back < RETURN_GAMES_AFFECTED else 1.0
def cap(p, returning): return min(p, HARD_CAP_P) if returning else p
# One-lock-a-week test (wp/nfl_lock.py, wp/lock_other.py, 2026-12-25). LEAD ONLY, forward-track, never raises a probability:
LOCK_LEAD = dict(sport="nfl", rule="week>=4, biggest favorite whose opponent starts a non-usual QB while its own usual QB starts", hist="244-45, 84.4% vs 80.0% priced, ROI +2.9% [-2.4,+8.1]; 2016+ +6.5% [-0.1,+12.8]; best of 6 rules tried")
DISMISSED += ["record / point-diff mismatch as a pick rule (NFL, soccer, NBA: already in the price)", "biggest favorite of the week (NFL -2.8% ROI, soccer 0.0%)", "cheaper-than--300 favorites (NFL -7.1%)"]
