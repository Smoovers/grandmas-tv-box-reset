import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live as L, scanner as S
def team(i, ab, name, ha, score): return {"id": str(i), "homeAway": ha, "score": str(score), "team": {"id": str(i), "abbreviation": ab, "displayName": name}}
def ev(eid, sp, home, away, hs, as_, period, clock, sit=None, detail="", odds="PHI -3.5"):
    return {"id": eid, "date": "2026-12-19T22:00Z", "status": {"period": period, "displayClock": clock, "type": {"state": "in", "detail": detail}},
            "competitions": [{"competitors": [team(1, home[0], home[1], "home", hs), team(2, away[0], away[1], "away", as_)], "situation": sit or {}, "odds": [{"details": odds}]}]}
# NFL: Eagles lead 20-10, 3rd & 8 at own 40 w/ ~6:00 left in 4th
nfl = ev("1", "nfl", ("PHI", "Philadelphia Eagles"), ("SEA", "Seattle Seahawks"), 20, 10, 4, "6:00",
         {"down": 3, "distance": 8, "possession": "1", "downDistanceText": "3rd & 8 at PHI 40", "homeTimeouts": 2, "awayTimeouts": 3})
nba = ev("2", "nba", ("LAL", "Los Angeles Lakers"), ("BOS", "Boston Celtics"), 100, 98, 4, "1:10", odds="BOS -2.5")
nhl = ev("3", "nhl", ("NYR", "New York Rangers"), ("BOS", "Boston Bruins"), 2, 2, 3, "4:00", odds="")
mlb = ev("4", "mlb", ("NYY", "New York Yankees"), ("BOS", "Boston Red Sox"), 3, 3, 9, "", {"outs": 1, "onFirst": True, "onSecond": False, "onThird": True}, detail="Bottom 9th", odds="")
for sp, e in (("nfl", nfl), ("nba", nba), ("nhl", nhl), ("mlb", mlb)):
    g = L.build_state(sp, e); wp = L.predict(sp, g["state"]); print(sp, f"home wp {wp:.1%}", {k: v for k, v in g["state"].items() if k in ("sd","sec","down","ytg","yl","spread","half","inning","outs","b1","b3")})
g = L.build_state("nfl", nfl); wp = L.predict("nfl", g["state"]); pv = L.play_value(g, wp); print("play value", {k: round(v, 3) for k, v in pv.items()})
assert 0.9 < wp < 0.99
# end-to-end with fake feeds: Kalshi asks 0.55 on a team the model likes ~80%
def fake_markets(series):
    if series != "KXNFLGAME": return []
    mk = lambda t, sub, ask, bid: {"ticker": f"KXNFLGAME-26DEC19SEAPHI-{t}", "event_ticker": "KXNFLGAME-26DEC19SEAPHI", "yes_sub_title": sub, "yes_ask_dollars": str(ask), "yes_bid_dollars": str(bid), "status": "open"}
    return [mk("PHI", "Philadelphia", 0.80, 0.78), mk("SEA", "Seattle", 0.22, 0.20)]
S.kalshi_markets = fake_markets
L.espn_events = lambda sp: [nfl] if sp == "nfl" else []
tmp = tempfile.mkdtemp(); L.STATE_F = tmp + "/s.json"; L.LOG_F = tmp + "/l.jsonl"; L.POLL = 1
issues = []; S.create_issue = lambda t, b: issues.append((t, b))
import time; _s = time.sleep; L.time.sleep = lambda x: _s(0.05)
S.name_match = S.name_match; json.dump({"odds_cache":{"NFL":{"games":[{"commence_time":"2026-12-19T22:00:00Z","home_team":"Philadelphia Eagles","away_team":"Seattle Seahawks","probs":{"Philadelphia Eagles":0.16,"Seattle Seahawks":0.84}}]}}},open(os.path.join(L.ROOT,"state.json.test"),"w")); L.get_prior = lambda sp,g,now: 0.97
L.run(0.06)
st = json.load(open(L.STATE_F)); print("open:", {k: (v["label"], v["ask"], v["wp"]) for k, v in st["open"].items()}); print("issues:", [i[0] for i in issues])
assert any("PHI" in k for k in st["open"]) or any("Philadelphia" in v["label"] for v in st["open"].values()), "expected paper entry"
L.espn_events = lambda sp: ([dict(nfl, status={"period": 4, "displayClock": "0:00", "type": {"state": "post", "detail": "Final"}})] if sp == "nfl" else [])
L.run(0.03); st = json.load(open(L.STATE_F)); print("closed:", [(c["label"], c["result"], c["pnl"]) for c in st["closed"]], st["score"])
print("OK")
