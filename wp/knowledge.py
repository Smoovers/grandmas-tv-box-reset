"""Soccer 'ball knowledge' helpers for live_soccer: red-card effects, lineup/rotation knowledge from ESPN history, and the outright-win / not-lose tiers."""
import gzip, json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RC = json.load(open(os.path.join(HERE, "redcard_model.json"))); LU = json.load(open(os.path.join(HERE, "lineup_model.json")))
M_FOR, M_OPP = RC["m_for"], RC["m_opp"]

def red_mult(rh, ra):
    """scoring-rate multipliers (home, away) for the rest of the match given red cards so far (fitted on 1,005 real single-red games)."""
    rh, ra = min(rh, 2), min(ra, 2)
    return (M_FOR ** rh) * (M_OPP ** ra), (M_FOR ** ra) * (M_OPP ** rh)

def load_hist():
    """team id -> chronological [(date, starters set, formation, {id: name})] from the harvested ESPN matches."""
    games = {}
    for f in glob.glob(os.path.join(ROOT, "data/espn/*.jsonl.gz")):
        try:
            for l in gzip.open(f, "rt"):
                r = json.loads(l)
                if r.get("status") == "STATUS_FULL_TIME": games[r["id"]] = r
        except Exception: pass
    hist = {}
    for r in sorted(games.values(), key=lambda r: r["date"]):
        for ro in r.get("rosters", []):
            st = {p["id"] for p in ro["players"] if p.get("st")}
            if len(st) == 11: hist.setdefault(ro["team"], []).append((r["date"], st, ro.get("formation"), {p["id"]: p.get("n") for p in ro["players"]}))
    return hist

def lineup_info(hist, tid, xi, form):
    """usual XI = players who started >=60% of the last 6 matches. returns missing regulars (names), changes vs last XI, formation shift."""
    h = hist.get(tid, [])[-6:]
    if len(h) < 4 or len(xi) != 11: return None
    cnt = {}
    for _, s, _, _ in h:
        for p in s: cnt[p] = cnt.get(p, 0) + 1
    usual = {p for p, n in cnt.items() if n >= 0.6 * len(h)}; names = {}
    for _, _, _, nm in h: names.update(nm)
    miss = usual - xi
    return dict(miss=len(miss), missing=[names.get(p, p) for p in miss], chg=len(xi - h[-1][1]), fshift=bool(form and h[-1][2] and form != h[-1][2]), prev_form=h[-1][2], form=form)

def lineup_mult(li_h, li_a):
    """tiny goal-rate adjustment from lineups (fitted out of time: +0.001 log loss, so deliberately small)."""
    if not li_h or not li_a: return 1.0, 1.0
    e1 = -LU["own_miss"] * li_h["miss"] - LU["own_chg"] * li_h["chg"] + LU["opp_miss"] * li_a["miss"]
    e2 = -LU["own_miss"] * li_a["miss"] - LU["own_chg"] * li_a["chg"] + LU["opp_miss"] * li_h["miss"]
    import math; return math.exp(e1), math.exp(e2)

WIN_P, WIN_MKT = 0.65, 0.60       # model backtest: 'win >= 65%' calls hit 75.4% (model 74.5%, market 72.0%); with market agreeing 77.7%
NL_P, NL_MKT = 0.82, 0.77         # 'not lose >= 82%' hit 89.5% (model 88.4%, market 87.2%); with market agreeing 90.3%

def tier_of(kind, code, fair, mid, reds, li_fav):
    """'WIN' = outright winner call (YES on a team), 'NOT-LOSE' = NO on the opponent's win market (team wins or draws).
    Both need the market to AGREE (when model and market disagreed, the market was closer to the truth) and no red cards.
    Blocked when the favourite is heavily rotated (>=5 changes or >=3 regulars missing)."""
    if reds or code == "D": return None
    if li_fav and (li_fav["chg"] >= 5 or li_fav["miss"] >= 3): return None
    if kind == "yes" and fair >= WIN_P and mid >= WIN_MKT: return "WIN"
    if kind == "no" and fair >= NL_P and mid >= NL_MKT: return "NOT-LOSE"
    return None


# ---- stoppage-time clock (wp/stoppage_fit.py: 7.3% of goals come after 90', stoppage ~6.3 min; the old model clamped the clock at 90 and thought NO goal could come) ----
import json as _json, os as _os
try: _ST = _json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "stoppage.json")))
except Exception: _ST = None
def rem_frac(m, F_old):
    """share of the match's goals still to come with m minutes completed. m<90: fitted cumulative shape; m>=90: stoppage share x expected stoppage left (floor 1 min)."""
    if m <= 0: return 1.0
    if _ST is None:
        m = int(min(m, 90)); return 1 - F_old[m - 1]
    if m < 90: return 1 - _ST["cum"][int(m) - 1]
    s = int(m) - 90; pmf = _ST["pmf"]; left = sum(pmf[j] * max(j - s, 0) for j in range(len(pmf))); return _ST["q"] * max(left, 1.0) / _ST["ES"]
