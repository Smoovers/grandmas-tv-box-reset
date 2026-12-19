#!/usr/bin/env python3
"""Kalshi multi-sport scanner (NFL, NBA, NHL, soccer).

READ-ONLY: never trades. Kalshi market prices are public, so no Kalshi key is needed for scanning.
It compares Kalshi YES prices with de-vigged sportsbook odds (The Odds API) and opens a GitHub
issue (-> phone notification) when a contract clears your rules.

Without Kalshi secrets, every ENTRY alert is assumed held until the game settles (skipped.txt to
opt out). With read-only Kalshi secrets, your real positions are tracked instead (portfolio.py).
"""
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
from concurrent.futures import ThreadPoolExecutor
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import portfolio

# ------------------------------------------------------------------ your rules
MIN_EDGE = 0.04              # fair - ask - fee must be at least 4 points
PER_GAME_CAP = 2.00          # dollars per contract-side per game
MAX_OPEN = 16.00             # dollars of open positions; entry alerts pause at the cap
DAILY_STOP = -4.00           # stop new entry alerts when today's realized P&L <= this
MIN_ASK = 0.08               # skip lottery tickets
MAX_ASK = 0.90               # skip the "95-cent trap"
MIN_MINUTES_TO_KICKOFF = 10  # pregame only
MIN_BOOKS = 3                # need at least this many sportsbooks for a fair price
SELL_GAP = 0.03              # SELL alert when Kalshi bid exceeds fair by this much
REASSESS_DROP = 0.05         # REASSESS alert when fair falls this much since entry
FEE_RATE = 0.07              # Kalshi taker fee approx: FEE_RATE * p * (1 - p), rounded up to the cent

# Odds API credit protection. Free tier = 500 credits/month. Budgets below are per calendar month
# on the free tier; set env BUDGET_SCALE (e.g. 40) if you buy a bigger plan.
BUDGET_SCALE = float(os.environ.get("BUDGET_SCALE", "1"))
CREDIT_RESERVE = 100         # scheduled runs never spend the last 100 credits (kept for testing)
TEST_RESERVE = 15            # manual 'Run workflow' tests may dip into that reserve, but not below this
LOW_CREDIT_ALERT = 120

# Priority order matters when credits run short. odds = Odds API sport key, series = Kalshi series.
SPORTS = [
    dict(name="NFL", series="KXNFLGAME", odds="americanfootball_nfl", refresh=45, window=6, budget=70),
    dict(name="NBA", series="KXNBAGAME", odds="basketball_nba", refresh=60, window=5, budget=55),
    dict(name="NHL", series="KXNHLGAME", odds="icehockey_nhl", refresh=60, window=5, budget=40),
]

# Soccer is discovered automatically every 24h: every Kalshi "<league> Game" series is paired with an
# Odds API soccer league, but only leagues from UEFA member countries (plus UEFA competitions).
SOCCER_OVERRIDES = {   # Kalshi series -> Odds API key, where title matching alone can't work
    "KXEPLGAME": "soccer_epl", "KXLALIGAGAME": "soccer_spain_la_liga", "KXSERIEAGAME": "soccer_italy_serie_a",
    "KXBUNDESLIGAGAME": "soccer_germany_bundesliga", "KXLIGUE1GAME": "soccer_france_ligue_one",
    "KXUCLGAME": "soccer_uefa_champs_league", "KXUELGAME": "soccer_uefa_europa_league",
    "KXUECLGAME": "soccer_uefa_europa_conference_league", "KXBELGIANPLGAME": "soccer_belgium_first_div",
}
SOCCER_BUDGET = {"soccer_epl": 40, "soccer_spain_la_liga": 15, "soccer_italy_serie_a": 15,
                 "soccer_germany_bundesliga": 12, "soccer_france_ligue_one": 12,
                 "soccer_uefa_champs_league": 8, "soccer_uefa_europa_league": 5,
                 "soccer_uefa_europa_conference_league": 5}
SOCCER_DEFAULT_BUDGET = 4
UEFA_WORDS = set("""uefa epl spl england english spain spanish italy italian germany german france french
netherlands dutch portugal portuguese belgium belgian turkey turkish scotland scottish greece greek
switzerland swiss austria austrian denmark danish sweden swedish norway norwegian poland polish czech
croatia croatian serbia serbian ukraine ukrainian romania romanian hungary hungarian israel israeli cyprus
bulgaria bulgarian slovakia slovenia finland finnish ireland irish wales welsh iceland icelandic kazakhstan
azerbaijan latvia latvian lithuania estonia bosnia albania armenia moldova malta luxembourg montenegro
macedonia kosovo belarus""".split())
NOT_TOP_LEAGUE = set("women womens cup pokal copa coppa coupe trophy friendlies qualifiers qualification segunda champ two b superettan ettan nations".split())
# -----------------------------------------------------------------------------

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
ODDS_BASE = "https://api.the-odds-api.com/v4/sports/"
STATE_FILE = "state.json"
SKIP_FILE = "skipped.txt"
PT = ZoneInfo("America/Los_Angeles")

# Kalshi yes_sub_title -> canonical name, for the few that are not simple subsets of the odds name
ALIASES = {
    "man city": "manchester city", "man united": "manchester united", "man utd": "manchester united",
    "spurs": "tottenham hotspur", "wolves": "wolverhampton wanderers", "nottm forest": "nottingham forest",
    "stade rennais": "rennes", "stade rennais fc": "rennes", "inter milano": "inter milan", "inter": "inter milan",
    "psg": "paris saint germain", "athletic": "athletic bilbao", "atletico": "atletico madrid",
    "gladbach": "monchengladbach", "leverkusen": "bayer leverkusen", "dortmund": "borussia dortmund",
}
STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ss", "the", "de", "club", "calcio", "wins", "sk", "fk"}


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
    """Median across books of each book's de-vigged probabilities (2-way, or 3-way with Draw).
    Returns {team: p, ..., 'Draw': p (soccer), '_books': n} or None if too few books."""
    home, away = game["home_team"], game["away_team"]
    per = {home: [], away: [], "Draw": []}
    nb = 0
    for bk in game.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk.get("key") != "h2h":
                continue
            o = {x["name"]: x["price"] for x in mk.get("outcomes", []) if x.get("price", 0) > 1}
            if home not in o or away not in o:
                continue
            imp = {k: 1.0 / o[k] for k in (home, away, "Draw") if k in o}
            tot = sum(imp.values())
            for k, v in imp.items():
                per[k].append(v / tot)
            nb += 1
    if nb < MIN_BOOKS:
        return None
    med = {k: statistics.median(v) for k, v in per.items() if len(v) >= MIN_BOOKS}
    tot = sum(med.values())
    out = {k: v / tot for k, v in med.items()}
    out["_books"] = nb
    return out


def edge(fair, ask):
    return fair - ask - fee(ask)


def contracts_for(ask, room):
    stake = min(PER_GAME_CAP, room)
    return max(0, int(stake // (ask + fee(ask))))


# ------------------------------------------------------------------ name matching
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace("-", " "))
    s = ALIASES.get(" ".join(s.split()), s)
    return [t for t in s.split() if t not in STOP and not t.isdigit()]


def name_match(sub, full):
    """Does Kalshi's yes_sub_title (e.g. 'Vallecano', 'New York R', 'Frankfurt') refer to this team?"""
    a, b = norm_tokens(sub), norm_tokens(full)
    if not a or not b:
        return False
    for t in a:
        if len(t) == 1:  # initial of another word: 'New York R' -> Rangers
            if not any(x.startswith(t) for x in b if x not in a):
                return False
        elif not any(t == x or (len(t) >= 5 and len(x) >= 5 and (x.startswith(t) or t.startswith(x)))
                     for x in b):
            return False
    return True


def group_events(markets):
    """{event_ticker: {'date': date, 'teams': [(sub_title, market)], 'tie': market|None}}"""
    ev = {}
    for m in markets:
        t = m.get("ticker", "")
        parts = t.split("-")
        if len(parts) != 3:
            continue
        et = m.get("event_ticker") or "-".join(parts[:2])
        try:
            d = datetime.strptime(parts[1][:7], "%y%b%d").date()
        except ValueError:
            continue
        e = ev.setdefault(et, {"date": d, "teams": [], "tie": None})
        sub = m.get("yes_sub_title") or re.sub(r" wins$", "", m.get("title", ""))
        if parts[2] == "TIE" or sub.strip().lower() == "tie":
            e["tie"] = m
        else:
            e["teams"].append((sub, m))
    return ev


def match_game(g, events):
    """Return {team_or_Draw: kalshi_market} for an Odds API game, or None."""
    cd = parse_time(g["commence_time"]).date()
    for e in events.values():
        if len(e["teams"]) != 2 or abs((e["date"] - cd).days) > 1:
            continue
        (s1, m1), (s2, m2) = e["teams"]
        for (a, ma), (b, mb) in (((s1, m1), (s2, m2)), ((s2, m2), (s1, m1))):
            if name_match(a, g["home_team"]) and name_match(b, g["away_team"]):
                out = {g["home_team"]: ma, g["away_team"]: mb}
                if e["tie"] is not None and "Draw" in g["probs"]:
                    out["Draw"] = e["tie"]
                return out
    return None


# ------------------------------------------------------------------ io helpers
def get_json(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "kalshi-scanner", **(headers or {})})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def odds_request(url):
    req = urllib.request.Request(url, headers={"User-Agent": "kalshi-scanner"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r), r.headers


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


def kalshi_markets(series):
    out, cursor = [], None
    while True:
        q = {"series_ticker": series, "status": "open", "limit": 1000}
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
    s.setdefault("spent", {})
    if not isinstance(s.get("odds_cache"), dict) or "games" in s["odds_cache"]:
        s["odds_cache"] = {}  # old single-sport cache format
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


# ------------------------------------------------------------------ portfolio + odds
def sync_portfolio(state, now):
    """If Kalshi secrets exist, make state['positions'] mirror what you actually hold.
    Returns the real positions dict, or None when sync is off/failed (assumed-held mode)."""
    if not portfolio.configured():
        return None
    try:
        real = portfolio.open_yes_positions(tuple(sp["series"] + "-" for sp in SPORTS + (state.get("soccer_map") or {}).get("leagues", [])))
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
            p = state["positions"][t] = {
                "ticker": t, "game": t.split("-")[1][7:], "team": t.split("-")[2], "ask": r["avg"] or 0.5,
                "fee": 0.0, "fair": None, "contracts": r["contracts"], "opened": now.isoformat(),
                "kickoff": "2100-01-01T00:00:00Z", "flags": {}, "source": "kalshi"}
        p["contracts"] = r["contracts"]
        if r["avg"]:
            p["ask"] = r["avg"]
        p["fee"] = fee(p["ask"])
    state["synced"] = True
    return real


DEMONYMS = {"danish": "denmark", "turkish": "turkey", "greek": "greece", "scottish": "scotland", "dutch": "netherlands",
            "english": "england", "spanish": "spain", "german": "germany", "french": "france", "italian": "italy",
            "swiss": "switzerland", "polish": "poland", "irish": "ireland", "welsh": "wales", "swedish": "sweden",
            "norwegian": "norway", "austrian": "austria", "belgian": "belgium", "portuguese": "portugal",
            "ukrainian": "ukraine", "croatian": "croatia", "serbian": "serbia", "romanian": "romania",
            "hungarian": "hungary", "israeli": "israel", "bulgarian": "bulgaria", "finnish": "finland",
            "icelandic": "iceland", "lig": "league", "liga": "league", "ligue": "league", "premier": "premier"}


def _tok(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return [DEMONYMS.get(t, t) for t in re.split(r"[^a-z0-9]+", s) if t]


def _same(a, b):
    return a == b or (len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5])


def discover_soccer(key, state, now):
    """UEFA-country soccer leagues present on both Kalshi (game-winner series) and the Odds API.
    Cached 24h in state. Returns [{name, series, odds, refresh, window, budget}]."""
    c = state.get("soccer_map")
    if c and now - parse_time(c["at"]) < timedelta(hours=24):
        return c["leagues"]
    try:
        osp = get_json("https://api.the-odds-api.com/v4/sports/?" + urllib.parse.urlencode({"apiKey": key, "all": "true"}))
        odds = {x["key"]: x for x in osp if x.get("group") == "Soccer"}
        ks = get_json(KALSHI + "/series?" + urllib.parse.urlencode({"category": "Sports", "tags": "Soccer"}))
        series = {x["ticker"]: x.get("title", "") for x in ks.get("series", []) if x["ticker"].endswith("GAME")}
    except Exception as ex:
        print("soccer discovery failed, using known leagues only:", ex)
        series, odds = {}, {}
    pairs, seen_odds = {}, set()
    for tk, ok in SOCCER_OVERRIDES.items():
        if (not series or tk in series) and (not odds or ok in odds):
            pairs[tk] = ok
            seen_odds.add(ok)
    unmapped = []
    for tk, title in series.items():
        if tk in pairs:
            continue
        kt = [t for t in _tok(title) if t not in ("game", "league")]
        cands = []
        for ok, x in odds.items():
            if ok in seen_odds:
                continue
            ot = _tok(ok.replace("soccer_", "") + " " + x.get("title", ""))
            words = set(ot)
            if not (words & UEFA_WORDS) or words & NOT_TOP_LEAGUE or re.search(r"\d$", ok):
                continue
            if kt and all(any(_same(a, b) for b in ot) for a in kt):
                cands.append((len(ot), ok))
        if cands and len({o for _, o in cands}) >= 1 and sorted(cands)[0][1] not in seen_odds:
            best = sorted(cands)[0][1]
            pairs[tk] = best
            seen_odds.add(best)
        else:
            unmapped.append(f"{tk} ({title})")
    leagues = [{"name": ok.replace("soccer_", ""), "series": tk, "odds": ok, "refresh": 90, "window": 5,
                "budget": SOCCER_BUDGET.get(ok, SOCCER_DEFAULT_BUDGET)} for tk, ok in pairs.items()]
    print(f"soccer discovery: {len(leagues)} leagues paired")
    print("  leagues:", ", ".join(l["name"] for l in leagues))
    if unmapped:
        print("  Kalshi soccer series with no UEFA/Odds pairing (ignored):", "; ".join(unmapped[:25]))
    state["soccer_map"] = {"at": now.isoformat(), "leagues": leagues}
    return leagues


def fetch_events(sp, key, cache, now):
    """Upcoming kickoffs for a league. Free endpoint but rate-limited: cached ~55 min, retried on 429.
    Returns (events, fresh)."""
    c = cache.get(sp["name"])
    if c and now - parse_time(c["at"]) < timedelta(minutes=55):
        return c["events"], False
    for attempt in range(3):
        try:
            ev = get_json(ODDS_BASE + sp["odds"] + "/events?" + urllib.parse.urlencode({"apiKey": key}))
            return [{"commence_time": e["commence_time"]} for e in ev], True
        except urllib.error.HTTPError as ex:
            if ex.code == 429 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            print(f"{sp['name']}: events lookup failed: {ex}")
            break
        except Exception as ex:
            print(f"{sp['name']}: events lookup failed: {ex}")
            break
    return (c["events"] if c else None), False


def get_fairs(sp, key, state, now, ev):
    """Games for one sport as [{home_team, away_team, commence_time, probs}] or None.

    The events call is free and decides if anything kicks off within the window. The odds call costs
    1 credit, so it runs only inside the window, at most every sp['refresh'] minutes, and within the
    sport's monthly budget and the global credit reserve.
    """
    name = sp["name"]
    if not ev:
        return None
    if not any(timedelta(0) < parse_time(e["commence_time"]) - now <= timedelta(hours=sp["window"])
               for e in ev):
        return None
    cache = state["odds_cache"].get(name)
    if cache and now - parse_time(cache["at"]) < timedelta(minutes=sp["refresh"] - 2):
        return cache["games"]
    month = now.strftime("%Y-%m")
    spent = state["spent"].setdefault(month, {}).get(name, 0)
    left = state.get("credits_left")
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    reserve = TEST_RESERVE if manual else CREDIT_RESERVE
    if (spent >= sp["budget"] * BUDGET_SCALE and not manual) or (left is not None and left <= reserve):
        print(f"{name}: odds budget used (spent {spent}, credits left {left}); using cache")
        return cache["games"] if cache else None
    raw, hdr = odds_request(ODDS_BASE + sp["odds"] + "/odds/?" + urllib.parse.urlencode(
        {"apiKey": key, "regions": "us", "markets": "h2h", "oddsFormat": "decimal"}))
    state["spent"][month][name] = spent + 1
    try:
        state["credits_left"] = int(hdr.get("x-requests-remaining"))
    except (TypeError, ValueError):
        pass
    games = []
    for g in raw:
        fp = fair_probs(g)
        if fp:
            games.append({"home_team": g["home_team"], "away_team": g["away_team"],
                          "commence_time": g["commence_time"],
                          "probs": {k: (round(v, 4) if k != "_books" else v) for k, v in fp.items()}})
    state["odds_cache"][name] = {"at": now.isoformat(), "games": games}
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

    for t in list(state["positions"]):  # drop anything you marked as skipped
        if is_skipped(t, pats):
            del state["positions"][t]
            state["ignored"].append(t)
            print("skipped by you:", t)

    real = sync_portfolio(state, now)
    fair_now = {}  # ticker -> (fair, market)
    unmatched = []

    sports = SPORTS + discover_soccer(key, state, now)
    ecache = state.setdefault("events_cache", {})
    with ThreadPoolExecutor(max_workers=3) as pool:  # free calls, rate-limited: few at a time
        results = list(pool.map(lambda sp: fetch_events(sp, key, ecache, now), sports))
    events_by = {}
    for sp, (evs, fresh) in zip(sports, results):
        events_by[sp["name"]] = evs
        if fresh:
            ecache[sp["name"]] = {"at": now.isoformat(), "events": evs}
    for sp in sports:
        games = get_fairs(sp, key, state, now, events_by.get(sp["name"]))
        if not games:
            continue
        try:
            events = group_events(kalshi_markets(sp["series"]))
        except Exception as ex:
            print(f"{sp['name']}: Kalshi fetch failed: {ex}")
            continue
        matched = 0
        for g in games:
            mk = match_game(g, events)
            if not mk:
                unmatched.append(f"{sp['name']}: {g['away_team']} @ {g['home_team']}")
                continue
            matched += 1
            kick = parse_time(g["commence_time"])
            pregame = kick - now > timedelta(minutes=MIN_MINUTES_TO_KICKOFF)
            for label, m in mk.items():
                p_fair = g["probs"].get(label)
                if p_fair is None:
                    continue
                t = m["ticker"]
                fair_now[t] = (p_fair, m)
                held = state["positions"].get(t)
                if held and held.get("source") == "kalshi":
                    held["kickoff"] = g["commence_time"]
                    if held["fair"] is None:
                        held["fair"] = round(p_fair, 4)
                ask = price(m, "yes_ask")
                if ask is None or not pregame or not (MIN_ASK <= ask <= MAX_ASK):
                    continue
                if (t in state["positions"] or t in state["ignored"] or t in state.get("alerted", [])
                        or is_skipped(t, pats)):
                    continue
                e = edge(p_fair, ask)
                if e < MIN_EDGE:
                    continue
                if realized_today(state, now) <= DAILY_STOP:
                    print("daily stop hit; no new entries")
                    continue
                n = contracts_for(ask, MAX_OPEN - exposure(state))
                if n < 1:
                    print("cap full; entry alert paused:", t)
                    continue
                f = fee(ask)
                pos = {"ticker": t, "game": f"{g['away_team']} @ {g['home_team']}", "team": label,
                       "ask": ask, "fee": f, "fair": round(p_fair, 4), "contracts": n,
                       "opened": now.isoformat(), "kickoff": g["commence_time"], "flags": {}}
                if real is None:   # assumed-held mode
                    state["positions"][t] = pos
                    after = exposure(state)
                    tail = f"Assumed held. If you skip it, add `{t}` to skipped.txt.\n"
                else:              # synced mode: tracked once you actually buy it
                    state.setdefault("alerted", []).append(t)
                    after = exposure(state) + n * (ask + f)
                    tail = "Tracked automatically once you buy it.\n"
                create_issue(
                    f"ENTRY [{sp['name']}]: {label} YES @ {ask:.2f} (fair {p_fair:.1%}, edge {e*100:.1f} pts)",
                    f"**{g['away_team']} @ {g['home_team']}**\n\n"
                    f"- Contract: `{t}`\n- Ask: {ask:.2f} + ~{f:.2f} fee\n"
                    f"- Fair (median of {g['probs'].get('_books', '?')} books, de-vigged): {p_fair:.1%}\n"
                    f"- Edge after fee: {e*100:.1f} pts\n- Suggested size: {n} contracts "
                    f"(about ${n*(ask+f):.2f})\n- Open exposure after this: "
                    f"${after:.2f} of ${MAX_OPEN:.0f}\n\n"
                    f"{tail}Check the live Kalshi ask before trading. Not financial advice.")
        print(f"{sp['name']}: {len(games)} odds games, {matched} matched to Kalshi")

    if unmatched:
        print("unmatched (no Kalshi market found; fine if Kalshi doesn't list them):")
        for u in unmatched[:15]:
            print("  ", u)

    # settlement + exit alerts for held positions
    for t, p in list(state["positions"].items()):
        kick = parse_time(p["kickoff"])
        if now > kick and p.get("source") == "kalshi":
            continue  # synced positions are closed by the portfolio sync
        if now > kick:
            try:
                mkt = kalshi_market(t)
            except Exception as ex:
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
        elif p["fair"] is not None and p["fair"] - fair >= REASSESS_DROP and not fl.get("reassess"):
            fl["reassess"] = True
            create_issue(
                f"REASSESS: {p['team']} fair fell {p['fair']:.1%} -> {fair:.1%}",
                f"`{t}` fair chance dropped {100*(p['fair']-fair):.1f} pts since entry "
                f"(line move, news, or injury). Check lineups before kickoff.")

    left = state.get("credits_left")
    month = now.strftime("%Y-%m")
    if left is not None and left <= LOW_CREDIT_ALERT and state.get("low_alert") != month:
        state["low_alert"] = month
        create_issue(f"Odds API credits low: {left} left this month",
                     "Scanning will slow down to protect the reserve. Upgrade the Odds API plan "
                     "or reduce sports in SPORTS (scanner.py).")

    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    print(f"open: {len(state['positions'])} positions, ${exposure(state):.2f} exposure"
          + (f", odds credits left: {left}" if left is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
