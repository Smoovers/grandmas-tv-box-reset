#!/usr/bin/env python3
"""Kalshi NFL moneyline scanner.

READ-ONLY: it never trades and never needs a Kalshi key (market prices are public).
It compares Kalshi YES prices with de-vigged sportsbook moneylines and opens a
GitHub issue (-> phone notification) when a contract clears your rules.

Every ENTRY alert is assumed to be held by you until the game settles, unless you
list it in skipped.txt. Held positions get SELL / REASSESS alerts.
"""
import json
import math
import os
import statistics
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import portfolio

# ------------------------------------------------------------------ your rules
MIN_EDGE = 0.04              # fair - ask - fee must be at least 4 points
PER_GAME_CAP = 2.00          # dollars per game
MAX_OPEN = 16.00             # dollars of assumed-open positions; entry alerts pause at the cap
DAILY_STOP = -4.00           # stop new entry alerts when today's realized P&L <= this
MIN_ASK = 0.08               # skip lottery tickets
MAX_ASK = 0.90               # skip the "95-cent trap"
MIN_MINUTES_TO_KICKOFF = 10  # pregame only
MIN_BOOKS = 3                # need at least this many sportsbooks for a fair price
SELL_GAP = 0.03              # SELL alert when Kalshi bid exceeds fair by this much
REASSESS_DROP = 0.05         # REASSESS alert when fair falls this much since entry
FEE_RATE = 0.07              # Kalshi taker fee approx: FEE_RATE * p * (1 - p), rounded up to the cent
# Free-tier budget: the odds feed gives 500 credits/month, 1 credit per odds call.
# Kalshi prices are free and re-read every run; sportsbook odds are cached and only
# refreshed when a game kicks off within WINDOW_HOURS.
ODDS_REFRESH_MIN = 28
WINDOW_HOURS = 7
# -----------------------------------------------------------------------------

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
ODDS_BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/"
ODDS = ODDS_BASE + "odds/"
STATE_FILE = "state.json"
SKIP_FILE = "skipped.txt"
PT = ZoneInfo("America/Los_Angeles")

# Odds API full name -> Kalshi ticker code
CODES = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAC",
    "Kansas City Chiefs": "KC", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LAR",
    "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "Seattle Seahawks": "SEA", "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


# ------------------------------------------------------------------ pure math
def fee(price):
    """Approximate Kalshi taker fee per contract, rounded up to the next cent."""
    return math.ceil(round(FEE_RATE * price * (1 - price) * 100, 6)) / 100


def devig_pair(dec_a, dec_b):
    """Proportional de-vig of a two-way market from decimal odds. Returns (p_a, p_b)."""
    ia, ib = 1.0 / dec_a, 1.0 / dec_b
    s = ia + ib
    return ia / s, ib / s


def fair_probs(game):
    """Median de-vigged win probability across books. None if too few books."""
    home, away = game["home_team"], game["away_team"]
    homes = []
    for bk in game.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk.get("key") != "h2h":
                continue
            o = {x["name"]: x["price"] for x in mk.get("outcomes", [])}
            if home in o and away in o and o[home] > 1 and o[away] > 1:
                homes.append(devig_pair(o[home], o[away])[0])
    if len(homes) < MIN_BOOKS:
        return None
    ph = statistics.median(homes)
    return {home: ph, away: 1 - ph, "_books": len(homes)}


def edge(fair, ask):
    return fair - ask - fee(ask)


def contracts_for(ask, room):
    stake = min(PER_GAME_CAP, room)
    return max(0, int(stake // (ask + fee(ask))))


# ------------------------------------------------------------------ io helpers
def get_json(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "kalshi-scanner", **(headers or {})})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v / 100 if v > 1 else v  # accept dollars (0.85) or cents (85)


def price(m, field):
    for key in (field + "_dollars", field):
        if m.get(key) is not None:
            v = num(m[key])
            if v is not None:
                return v
    return None


def kalshi_markets():
    out, cursor = [], None
    while True:
        q = {"series_ticker": "KXNFLGAME", "status": "open", "limit": 1000}
        if cursor:
            q["cursor"] = cursor
        d = get_json(KALSHI + "/markets?" + urllib.parse.urlencode(q))
        out += d.get("markets", [])
        cursor = d.get("cursor")
        if not cursor:
            return out


def kalshi_market(ticker):
    return get_json(KALSHI + "/markets/" + ticker).get("market", {})


def create_issue(title, body):
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    print("ALERT:", title)
    if not token or not repo or os.environ.get("DRY_RUN"):
        print(body)
        return
    data = json.dumps({"title": title, "body": body}).encode()
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/issues", data=data, method="POST",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "User-Agent": "kalshi-scanner"})
    urllib.request.urlopen(req, timeout=25).read()


def load_state():
    try:
        with open(STATE_FILE) as f:
            s = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        s = {}
    s.setdefault("positions", {})
    s.setdefault("closed", [])
    s.setdefault("ignored", [])
    return s


def skip_patterns():
    try:
        with open(SKIP_FILE) as f:
            return [l.strip().upper() for l in f if l.strip() and not l.startswith("#")]
    except FileNotFoundError:
        return []


def is_skipped(ticker, pats):
    return any(p in ticker.upper() for p in pats)


def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def exposure(state):
    return sum(p["contracts"] * (p["ask"] + p["fee"]) for p in state["positions"].values())


def realized_today(state, now):
    d = now.astimezone(PT).date().isoformat()
    return sum(c["pnl"] for c in state["closed"] if c["closed_pt_date"] == d)


def sync_portfolio(state, now):
    """If Kalshi secrets exist, make state['positions'] mirror what you actually hold.
    Returns the real positions dict, or None when sync is off/failed (assumed-held mode)."""
    if not portfolio.configured():
        return None
    try:
        real = portfolio.open_yes_positions()
    except Exception as ex:
        print("portfolio sync failed, using assumed positions this run:", ex)
        return None
    for t, p in list(state["positions"].items()):
        if t in real:
            continue
        if p.get("source") == "kalshi":  # you held it and it's gone: settled or sold
            try:
                res = kalshi_market(t).get("result")
            except Exception:
                res = None
            if res in ("yes", "no"):
                cost = p["contracts"] * (p["ask"] + p["fee"])
                pnl = (p["contracts"] - cost) if res == "yes" else -cost
                state["closed"].append({"ticker": t, "game": p["game"], "result": res,
                                        "pnl": round(pnl, 2),
                                        "closed_pt_date": now.astimezone(PT).date().isoformat()})
        del state["positions"][t]  # assumed-but-never-bought positions just disappear
    for t, r in real.items():
        p = state["positions"].get(t)
        if not p:
            code = t.split("-")[2]
            p = state["positions"][t] = {
                "ticker": t, "game": t.split("-")[1][7:], "team": code, "ask": r["avg"] or 0.5,
                "fee": 0.0, "fair": None, "contracts": r["contracts"], "opened": now.isoformat(),
                "kickoff": "2100-01-01T00:00:00Z", "flags": {}, "source": "kalshi"}
        p["contracts"] = r["contracts"]
        if r["avg"]:
            p["ask"] = r["avg"]
        p["fee"] = fee(p["ask"])
    state["synced"] = True
    return real


def get_fairs(key, state, now):
    """Return [{home_team, away_team, commence_time, probs}] or None if nothing is near kickoff.

    The events call is free. The odds call costs 1 credit, so it only runs when a game
    starts within WINDOW_HOURS and the cache is older than ODDS_REFRESH_MIN.
    """
    try:
        ev = get_json(ODDS_BASE + "events?" + urllib.parse.urlencode({"apiKey": key}))
        soon = [e for e in ev if timedelta(0) < parse_time(e["commence_time"]) - now
                <= timedelta(hours=WINDOW_HOURS)]
        if not soon and not state["positions"]:
            return None
    except Exception as ex:  # if the free call fails, fall through to the cache rules
        print("events lookup failed:", ex)
    cache = state.get("odds_cache")
    if cache and now - parse_time(cache["at"]) < timedelta(minutes=ODDS_REFRESH_MIN):
        return cache["games"]
    raw = get_json(ODDS + "?" + urllib.parse.urlencode(
        {"apiKey": key, "regions": "us", "markets": "h2h", "oddsFormat": "decimal"}))
    games = []
    for g in raw:
        fp = fair_probs(g)
        if fp:
            games.append({"home_team": g["home_team"], "away_team": g["away_team"],
                          "commence_time": g["commence_time"],
                          "probs": {k: round(v, 4) if k != "_books" else v for k, v in fp.items()}})
    state["odds_cache"] = {"at": now.isoformat(), "games": games}
    return games


# ------------------------------------------------------------------ main
def main():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        print("ODDS_API_KEY not set; nothing to do.")
        return 0
    now = datetime.now(timezone.utc)
    state = load_state()
    pats = skip_patterns()

    # drop anything you marked as skipped
    for t in list(state["positions"]):
        if is_skipped(t, pats):
            del state["positions"][t]
            state["ignored"].append(t)
            print("skipped by you:", t)

    real = sync_portfolio(state, now)
    games = get_fairs(key, state, now)
    if games is None:
        print("no NFL kickoff within window; skipping odds (no credits used)")
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, sort_keys=True)
        return 0
    by_pair = {}
    for m in kalshi_markets():
        parts = m["ticker"].split("-")
        if len(parts) == 3 and len(parts[1]) > 7:
            by_pair.setdefault(parts[1][7:], {})[parts[2]] = m

    fair_now = {}  # ticker -> (fair, market)
    for g in games:
        h, a = CODES.get(g["home_team"]), CODES.get(g["away_team"])
        if not h or not a:
            continue
        mk = by_pair.get(a + h)
        fp = g["probs"]
        if not mk or not fp:
            continue
        kick = parse_time(g["commence_time"])
        pregame = kick - now > timedelta(minutes=MIN_MINUTES_TO_KICKOFF)
        for team in (g["home_team"], g["away_team"]):
            m = mk.get(CODES[team])
            if not m:
                continue
            fair_now[m["ticker"]] = (fp[team], m)
            held = state["positions"].get(m["ticker"])
            if held and held.get("source") == "kalshi":
                held["kickoff"] = g["commence_time"]
                if held["fair"] is None:
                    held["fair"] = round(fp[team], 4)
            ask = price(m, "yes_ask")
            if ask is None or not pregame or not (MIN_ASK <= ask <= MAX_ASK):
                continue
            t = m["ticker"]
            if (t in state["positions"] or t in state["ignored"] or t in state.get("alerted", [])
                    or is_skipped(t, pats)):
                continue
            e = edge(fp[team], ask)
            if e < MIN_EDGE:
                continue
            if realized_today(state, now) <= DAILY_STOP:
                print("daily stop hit; no new entries")
                continue
            room = MAX_OPEN - exposure(state)
            n = contracts_for(ask, room)
            if n < 1:
                print("cap full; entry alert paused:", t)
                continue
            f = fee(ask)
            pos = {
                "ticker": t, "game": f"{g['away_team']} @ {g['home_team']}", "team": team,
                "ask": ask, "fee": f, "fair": round(fp[team], 4), "contracts": n,
                "opened": now.isoformat(), "kickoff": g["commence_time"], "flags": {}}
            if real is None:   # assumed-held mode
                state["positions"][t] = pos
                after = exposure(state)
                tail = f"Assumed held. If you skip it, add `{t}` to skipped.txt.\n"
            else:              # synced mode: it is only tracked once you actually buy it
                state.setdefault("alerted", []).append(t)
                after = exposure(state) + n * (ask + f)
                tail = "Tracked automatically once you buy it.\n"
            create_issue(
                f"ENTRY: {team} YES @ {ask:.2f} (fair {fp[team]:.1%}, edge {e*100:.1f} pts)",
                f"**{g['away_team']} @ {g['home_team']}**\n\n"
                f"- Contract: `{t}`\n- Ask: {ask:.2f} + ~{f:.2f} fee\n"
                f"- Fair (median of {fp['_books']} books, de-vigged): {fp[team]:.1%}\n"
                f"- Edge after fee: {e*100:.1f} pts\n- Suggested size: {n} contracts "
                f"(about ${n*(ask+f):.2f})\n- Open exposure after this: "
                f"${after:.2f} of ${MAX_OPEN:.0f}\n\n"
                f"{tail}"
                f"Check the live Kalshi ask before trading. Not financial advice.")

    # settlement + exit alerts for assumed-held positions
    for t, p in list(state["positions"].items()):
        kick = parse_time(p["kickoff"])
        if now > kick and p.get("source") == "kalshi":
            continue  # synced positions are closed by the portfolio sync
        if now > kick:
            try:
                mkt = kalshi_market(t)
            except Exception as ex:  # keep going if one lookup fails
                print("lookup failed", t, ex)
                continue
            res = mkt.get("result")
            if mkt.get("status") in ("finalized", "settled") and res in ("yes", "no"):
                cost = p["contracts"] * (p["ask"] + p["fee"])
                pnl = (p["contracts"] - cost) if res == "yes" else -cost
                state["closed"].append({
                    "ticker": t, "game": p["game"], "result": res, "pnl": round(pnl, 2),
                    "closed_pt_date": now.astimezone(PT).date().isoformat()})
                del state["positions"][t]
                print(f"settled {t}: {res} pnl {pnl:+.2f}")
            continue
        if t not in fair_now:
            continue
        fair, m = fair_now[t]
        bid = price(m, "yes_bid")
        fl = p["flags"]
        if bid is not None and bid - fair >= SELL_GAP and not fl.get("sell"):
            fl["sell"] = True
            create_issue(
                f"SELL: {p['team']} YES bid {bid:.2f} vs fair {fair:.1%}",
                f"`{t}` bid {bid:.2f} is {100*(bid-fair):.1f} pts above fair {fair:.1%}. "
                f"You entered at {p['ask']:.2f}. Selling captures more than holding is worth. "
                f"Once you exit it stops tracking (in assumed mode, add it to skipped.txt).")
        elif p["fair"] - fair >= REASSESS_DROP and not fl.get("reassess"):
            fl["reassess"] = True
            create_issue(
                f"REASSESS: {p['team']} fair fell {p['fair']:.1%} -> {fair:.1%}",
                f"`{t}` fair chance dropped {100*(p['fair']-fair):.1f} pts since entry "
                f"(line move, news, or injury). Check lineups before kickoff.")

    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    print(f"open: {len(state['positions'])} positions, ${exposure(state):.2f} exposure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
