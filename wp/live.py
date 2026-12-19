"""Live win-probability engine (PAPER TRADING ONLY, read-only).

Every ~30s: read live game state from ESPN, compute a win probability from models trained on
119k historical games (NFL/NBA/NHL/MLB), compare with Kalshi's live price for that game, log both,
and open a PAPER position when the model disagrees by a wide margin for 2 polls in a row.
It never places a real order. Results (model vs market, paper P&L) accumulate in live_state.json.
"""
import os, sys, re, json, time, math, unicodedata
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import scanner as S
import numpy as np, pandas as pd, joblib
from statistics import NormalDist
SIGMA = json.load(open(os.path.join(HERE, 'spread_sigma.json')))

LIVE_MIN_EDGE = 0.08      # model fair - ask - fee, in probability points (wide: feed latency + model error)
MAX_SPREAD = 0.05         # skip illiquid books (ask - bid)
MIN_ASK, MAX_ASK = 0.10, 0.90
PERSIST = 2               # edge must hold on this many consecutive polls
MAX_DISAGREE = 0.20       # model vs market gap this big is far more likely a data/state bug than an edge
PAPER_STAKE = 1.00        # dollars per paper trade
POLL = 30
LOG_EVERY = 60            # seconds between calibration samples per game
ESPN = "https://site.api.espn.com/apis/site/v2/sports/%s/scoreboard"
SPORTS = {
    "nfl": dict(espn="football/nfl", series="KXNFLGAME"),
    "nba": dict(espn="basketball/nba", series="KXNBAGAME"),
    "nhl": dict(espn="hockey/nhl", series="KXNHLGAME"),
    "mlb": dict(espn="baseball/mlb", series="KXMLBGAME"),
}
STATE_F = os.path.join(ROOT, "live_state.json"); LOG_F = os.path.join(ROOT, "live_log.jsonl")
NFL_FEATS = ["sd", "sec", "sd_sqrt", "spread", "down", "ytg", "yl", "home_poss", "to_home", "to_away", "half", "ot"]
_models = {}


def model(sport):
    if sport not in _models:
        m = joblib.load(os.path.join(HERE, f"{sport}_wp.joblib"))
        _models[sport] = (m, NFL_FEATS) if sport == "nfl" else (m["model"], m["feats"])
    return _models[sport]


def predict(sport, st):
    m, feats = model(sport)
    return float(m.predict_proba(pd.DataFrame([{k: st.get(k, 0) for k in feats}])[feats])[0, 1])


# ------------------------------------------------------------------ state builders (ESPN -> model features)
def clock_secs(txt):
    try:
        if ":" in txt:
            a, b = txt.split(":")[:2]; return int(a) * 60 + int(float(b))
        return int(float(txt))          # e.g. "45.3" seconds left
    except Exception:
        return 0


def spread_home(comp, home_abbr):
    """Pregame spread, home-favoured positive (nflverse convention)."""
    try:
        o = (comp.get("odds") or [{}])[0]
        det = o.get("details") or ""
        m = re.match(r"\s*([A-Z]{2,4})\s*([+-]?\d+(?:\.\d+)?)", det)
        if m:
            fav, n = m.group(1), abs(float(m.group(2)))
            return n if fav == home_abbr else -n
        if o.get("spread") is not None:
            return None
    except Exception:
        pass
    return None


def build_state(sport, ev):
    comp = ev["competitions"][0]
    st_ = ev["status"]; period = int(st_.get("period") or 0); clock = clock_secs(st_.get("displayClock", "0:00"))
    teams = {c["homeAway"]: c for c in comp["competitors"]}
    h, a = teams["home"], teams["away"]
    hs, as_ = int(float(h.get("score") or 0)), int(float(a.get("score") or 0))
    sd = hs - as_; habbr = h["team"].get("abbreviation", "")
    sp = spread_home(comp, habbr); sit = comp.get("situation") or {}
    out = dict(home=h["team"].get("displayName", ""), away=a["team"].get("displayName", ""), hs=hs, as_=as_, sd=sd,
               period=period, clock=clock, extra={}, has_sp=sp is not None)
    if sport == "nfl":
        if period <= 4: sec = (4 - period) * 900 + clock
        else: sec = clock
        down = int(sit.get("down") or 0); ytg = int(sit.get("distance") or 0)
        poss_id = str(sit.get("possession") or ""); home_poss = 1 if poss_id and poss_id == str(h.get("id", h["team"].get("id", ""))) else 0
        yl = 50
        txt = (sit.get("downDistanceText") or sit.get("shortDownDistanceText") or sit.get("possessionText") or "")
        m = re.search(r"(?:at|@)\s+([A-Z]{2,4})\s+(\d+)", txt)
        if m:
            side, n = m.group(1), int(m.group(2))
            pos_abbr = habbr if home_poss else a["team"].get("abbreviation", "")
            yl = 100 - n if side == pos_abbr else n
        elif sit.get("yardLine") is not None:
            yl = int(sit["yardLine"])
        th, ta = sit.get("homeTimeouts", 3), sit.get("awayTimeouts", 3)
        out.update(sec=sec, state=dict(sd=sd, sec=sec, sd_sqrt=sd / math.sqrt(sec + 30), spread=sp or 0.0, down=down, ytg=ytg, yl=yl,
                   home_poss=home_poss, to_home=th, to_away=ta, half=int(sec <= 1800), ot=int(period >= 5)))
        out["extra"] = dict(down=down, ytg=ytg, yl=yl, home_poss=home_poss, has_sp=sp is not None)
    elif sport == "nba":
        ot = int(period > 4); sec = clock if ot else (4 - period) * 720 + clock
        out.update(sec=sec, state=dict(sd=sd, sec=sec, ot=ot, spread=sp or 0.0, has_sp=int(sp is not None), qtr=min(period, 5),
                   sd_sqrt=sd / math.sqrt(sec + 60)))
    elif sport == "nhl":
        ot = int(period > 3); sec = 0 if ot else (3 - period) * 1200 + clock
        out.update(sec=sec, state=dict(sd=sd, sec=sec, ot=ot, sk_diff=0, period=min(period, 5), sd_sqrt=sd / math.sqrt(sec + 60)))
    elif sport == "mlb":
        det = (st_.get("type", {}).get("detail") or st_.get("type", {}).get("shortDetail") or "").lower()
        inn = max(period, 1); half = 1 if det.startswith(("bot", "mid")) else 0
        outs = int(sit.get("outs") or 0)
        b1, b2, b3 = int(bool(sit.get("onFirst"))), int(bool(sit.get("onSecond"))), int(bool(sit.get("onThird")))
        if det.startswith("end"): inn, half, outs, b1, b2, b3 = inn + 1, 0, 0, 0, 0, 0
        if det.startswith("mid"): outs, b1, b2, b3 = 0, 0, 0, 0
        out.update(sec=(9 - inn) * 3, state=dict(sd=sd, inning=min(inn, 12), half=half, outs=min(outs, 2), b1=b1, b2=b2, b3=b3,
                   sd_inn=sd / math.sqrt(max(9 - min(inn, 12) + 1, 0.5))))
    return out


# ------------------------------------------------------------------ NFL "what is this play worth"
_conv = json.load(open(os.path.join(HERE, "conv_table.json")))
def _bucket(y):
    return 1 if y <= 1 else 2 if y == 2 else 3 if y == 3 else 4 if y <= 5 else 6 if y <= 7 else 8 if y <= 9 else 10 if y <= 12 else 14


def play_value(g, wp_home):
    """3rd/4th down only: P(convert) x WP(convert) + P(fail) x WP(fail), from the possessing team's side."""
    ex = g["extra"]; down, ytg, yl = ex.get("down"), ex.get("ytg"), ex.get("yl")
    if down not in (3, 4) or not ytg: return None
    key = f"{down}_{_bucket(ytg)}"
    if key not in _conv: return None
    p = _conv[key][0]; s = dict(g["state"]); hp = ex["home_poss"]
    def wp_of(x):
        x = dict(x); x["sd_sqrt"] = x["sd"] / math.sqrt(x["sec"] + 30); return predict("nfl", x)
    ok = dict(s); ok.update(down=1, ytg=min(10, max(yl - ytg - 2, 1)), yl=max(yl - ytg - 2, 1), sec=max(s["sec"] - 6, 0))
    if down == 3:
        bad = dict(s); bad.update(down=4, sec=max(s["sec"] - 6, 0))
    else:
        bad = dict(s); bad.update(down=1, ytg=10, yl=100 - yl, home_poss=1 - hp, to_home=s["to_away"], to_away=s["to_home"], sec=max(s["sec"] - 6, 0))
    w_ok, w_bad = wp_of(ok), wp_of(bad)
    side = (lambda w: w) if hp else (lambda w: 1 - w)      # convert to possessing team's perspective
    exp = p * w_ok + (1 - p) * w_bad
    return dict(p=p, n=_conv[key][1], wp_ok=side(w_ok), wp_bad=side(w_bad), wp_now=side(wp_home), exp=side(exp))


# ------------------------------------------------------------------ io
def get_prior(sport, g, now):
    """Pregame devigged sportsbook P(home wins), from the pregame scanner's odds cache (state.json)."""
    try:
        oc = json.load(open(os.path.join(ROOT, "state.json"))).get("odds_cache", {}).get(sport.upper(), {})
        for gm in oc.get("games") or []:
            if abs((S.parse_time(gm["commence_time"]) - now).total_seconds()) > 20 * 3600: continue
            if S.name_match(g["home"], gm["home_team"]) and S.name_match(g["away"], gm["away_team"]):
                return gm["probs"].get(gm["home_team"])
    except Exception as e:
        print("  prior lookup error", e)
    return None


def espn_events(sport):
    try:
        return S.get_json(ESPN % SPORTS[sport]["espn"]).get("events", [])
    except Exception as e:
        print(f"  {sport}: espn error {e}"); return []


def load_state():
    try: return json.load(open(STATE_F))
    except Exception: return {"open": {}, "closed": [], "seen": {}, "score": {"games": 0, "n": 0, "ll_model": 0.0, "ll_mkt": 0.0}, "samples": {}}


def clip(p): return min(max(p, 0.01), 0.99)


def settle(state, key, g, outcome_home):
    """Game finished: score paper trades + model-vs-market log loss."""
    for tk, pos in list(state["open"].items()):
        if pos["game"] != key: continue
        won = (pos["side"] == "home") == bool(outcome_home)
        pnl = pos["n"] * ((1 - pos["ask"]) if won else -pos["ask"]) - pos["fee"] * pos["n"]
        pos.update(result="WIN" if won else "LOSS", pnl=round(pnl, 2)); state["closed"].append(pos); del state["open"][tk]
        S.create_issue(f"LIVE PAPER settled: {pos['sport'].upper()} {pos['label']} {pos['result']} {pos['pnl']:+.2f}",
                       f"Paper trade (no real money). Entry {pos['ask']:.2f} model {pos['wp']:.0%}. {g['away']} @ {g['home']} final {g['as_']}-{g['hs']}.")
    smp = state["samples"].pop(key, [])
    sc = state["score"]
    if smp:
        sc["games"] += 1
        for wp, mid in smp:
            y = 1.0 if outcome_home else 0.0
            sc["n"] += 1; sc["ll_model"] += -(y * math.log(clip(wp)) + (1 - y) * math.log(1 - clip(wp)))
            sc["ll_mkt"] += -(y * math.log(clip(mid)) + (1 - y) * math.log(1 - clip(mid)))


def run(minutes, dry=False):
    state = load_state(); end = time.time() + minutes * 60; poll = 0
    km = {}; last_k = 0
    while True:
        poll += 1; now = datetime.now(timezone.utc); t0 = time.time()
        if t0 - last_k > 25 or not km:     # refresh Kalshi markets (public, no auth)
            for sp, c in SPORTS.items():
                try: km[sp] = S.group_events(S.kalshi_markets(c["series"]))
                except Exception as e: print(f"  kalshi {sp}: {e}"); km.setdefault(sp, {})
            last_k = t0
        live = 0
        for sp in SPORTS:
            evs = espn_events(sp)
            if poll == 1:
                st_c = {}
                for e in evs: st_c[e["status"]["type"].get("state")] = st_c.get(e["status"]["type"].get("state"), 0) + 1
                print(f"  {sp}: espn events by state {st_c}")
                for e in evs[:1]:
                    c0 = e["competitions"][0]; print("   keys:", sorted(c0.keys())[:25], "| situation keys:", sorted((c0.get("situation") or {}).keys()), "| odds:", json.dumps((c0.get("odds") or [{}])[0])[:160])
            for ev in evs:
                stt = ev["status"]["type"].get("state")
                key = f"{sp}:{ev['id']}"
                try: g = build_state(sp, ev)
                except Exception as e:
                    print(f"  {key}: parse error {e}"); continue
                if stt == "post":
                    if key in state["seen"] and not state["seen"][key].get("done") and g["hs"] != g["as_"]:
                        settle(state, key, g, g["hs"] > g["as_"]); state["seen"][key]["done"] = True
                    continue
                if stt != "in": continue
                live += 1
                state["seen"].setdefault(key, {"t": now.isoformat(), "n": 0})
                if poll == 1 and live <= 2: print("  raw sample:", json.dumps(ev["competitions"][0].get("situation") or {})[:300])
                seen = state["seen"][key]
                if seen.get("prior") is None: seen["prior"] = get_prior(sp, g, now)
                prior = seen["prior"]; why = ""
                if sp in ("nfl", "nba"):
                    if not g["has_sp"]:
                        if prior is None: why = "no pregame line"
                        else:
                            g["state"]["spread"] = NormalDist().inv_cdf(min(max(prior, 0.02), 0.98)) * SIGMA[sp]
                            if sp == "nba": g["state"]["has_sp"] = 1
                elif sp == "nhl" and g["period"] < 3: why = "NHL scanned in 3rd period/OT only"
                elif sp == "mlb" and g["state"]["inning"] < 7: why = "MLB scanned from the 7th inning only"
                wp = predict(sp, g["state"])
                gm = {"commence_time": ev["date"], "home_team": g["home"], "away_team": g["away"], "probs": {}}
                mk = S.match_game(gm, km.get(sp, {}))
                line = f"  {sp.upper()} {g['away']} {g['as_']}-{g['hs']} {g['home']} P{g['period']} {ev['status'].get('displayClock','')}: model home {wp:.1%}"
                if not mk:
                    print(line + " | no Kalshi match"); continue
                mh, ma = mk[g["home"]], mk[g["away"]]
                ah, bh = S.price(mh, "yes_ask"), S.price(mh, "yes_bid"); aa, ba = S.price(ma, "yes_ask"), S.price(ma, "yes_bid")
                mid = (ah + bh) / 2 if ah and bh else None
                print(line + (f" | kalshi home {bh:.2f}/{ah:.2f}" if mid else " | no quote"))
                if mid is None: continue
                if why: print(f"    observe only: {why}"); continue
                sus = abs(wp - mid) > MAX_DISAGREE
                if sus: print(f"    SUSPECT: model {wp:.0%} vs market {mid:.0%} differ by >{MAX_DISAGREE:.0%}; treated as a probable bug, no trade")
                state["seen"][key]["n"] += 1
                if time.time() - state["seen"][key].get("lastlog", 0) >= LOG_EVERY:
                    state["seen"][key]["lastlog"] = time.time(); 
                    if not sus: state["samples"].setdefault(key, []).append([round(wp, 4), round(mid, 4)])
                    with open(LOG_F, "a") as f:
                        f.write(json.dumps(dict(t=now.isoformat(timespec="seconds"), g=key, wp=round(wp, 4), mid=round(mid, 4), sd=g["sd"], sec=g["sec"], p=g["period"], sus=int(sus))) + "\n")
                # edge check on both sides
                for side, p_side, ask, bid, m in (("home", wp, ah, bh, mh), ("away", 1 - wp, aa, ba, ma)):
                    tk = m["ticker"]; pk = f"{key}:{side}"
                    ok = (not sus) and ask and bid is not None and MIN_ASK <= ask <= MAX_ASK and (ask - bid) <= MAX_SPREAD
                    e = S.edge(p_side, ask) if ok else -1
                    cnt = state["seen"][key].setdefault("streak", {})
                    cnt[side] = cnt.get(side, 0) + 1 if e >= LIVE_MIN_EDGE else 0
                    if cnt[side] >= PERSIST and tk not in state["open"] and not any(c["ticker"] == tk for c in state["closed"]):
                        n = max(int(PAPER_STAKE // ask), 1); label = g["home"] if side == "home" else g["away"]
                        pos = dict(ticker=tk, game=key, sport=sp, side=side, label=label, ask=ask, wp=round(p_side, 4), n=n, fee=S.fee(ask), t=now.isoformat(timespec="seconds"))
                        state["open"][tk] = pos
                        pv = play_value(g, wp) if sp == "nfl" else None
                        body = (f"PAPER ONLY (no real order). {g['away']} {g['as_']} - {g['hs']} {g['home']}, period {g['period']}, clock {ev['status'].get('displayClock')}.\n\n"
                                f"Model says {label} wins {p_side:.0%}. Kalshi asks {ask:.2f} (fee ~{S.fee(ask):.2f}). Edge {e*100:.1f} pts, held {PERSIST} polls.\n")
                        if pv: body += (f"\n3rd/4th-down view ({pv['n']:,} similar plays): convert {pv['p']:.0%} -> poss. team WP {pv['wp_ok']:.0%}; "
                                        f"fail -> {pv['wp_bad']:.0%}; now {pv['wp_now']:.0%}, expected after play {pv['exp']:.0%}.\n")
                        body += "\nIf the model and the market disagree this much, first ask what the model can't see (injury, ejection, weather, stale feed)."
                        print(f"  >>> PAPER ENTRY {label} @ {ask:.2f} model {p_side:.0%} edge {e*100:.1f}")
                        S.create_issue(f"LIVE PAPER: {sp.upper()} {label} @ {ask:.2f} (model {p_side:.0%})", body)
        print(f"poll {poll}: {live} live game(s), {len(state['open'])} paper open")
        if not live and poll >= 2 and not any(True for _ in state["open"]): pass
        json.dump(state, open(STATE_F, "w"), indent=1, sort_keys=True)
        if time.time() + POLL >= end: break
        time.sleep(max(POLL - (time.time() - t0), 1))
    sc = state["score"]
    if sc["n"]: print(f"scoreboard: {sc['games']} games, {sc['n']} samples: model logloss {sc['ll_model']/sc['n']:.4f} vs market {sc['ll_mkt']/sc['n']:.4f}")
    json.dump(state, open(STATE_F, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 5)
