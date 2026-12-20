"""Harvest finished soccer matches from ESPN (runs on Actions): score, formations, starting XIs, subs, team stats (shots, possession...), goal/card events, venue.
Output: data/espn/<slug>_<START>_<END>.jsonl.gz  (one match per line). No odds anywhere."""
import os, sys, json, gzip, time
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as S
B = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SLUGS = os.environ.get("SLUGS", "eng.1,esp.1,ger.1,ita.1,fra.1,ned.1,por.1,tur.1,sco.1,bel.1,gre.1").split(",")
START = os.environ.get("START", "2025-08-01"); END = os.environ.get("END", datetime.utcnow().strftime("%Y-%m-%d")); SAMPLE = os.environ.get("SAMPLE") == "1"
os.makedirs("data/espn", exist_ok=True)
def get(u):
    for i in range(4):
        try: time.sleep(0.12); return S.get_json(u)
        except Exception as e:
            if i == 3: return None
            time.sleep(1 + i)
def compact(su):
    out = {}
    h = su.get("header", {}); c = (h.get("competitions") or [{}])[0]
    out["status"] = (c.get("status") or {}).get("type", {}).get("name")
    out["teams"] = [dict(ha=t.get("homeAway"), id=t["team"].get("id"), name=t["team"].get("displayName"), score=t.get("score"), winner=t.get("winner")) for t in c.get("competitors", [])]
    out["stats"] = [dict(ha=None, id=t.get("team", {}).get("id"), s={x.get("name"): x.get("displayValue") for x in t.get("statistics", [])}) for t in (su.get("boxscore") or {}).get("teams", [])]
    out["rosters"] = [dict(ha=r.get("homeAway"), team=r.get("team", {}).get("id"), formation=r.get("formation"),
        players=[dict(id=(p.get("athlete") or {}).get("id"), n=(p.get("athlete") or {}).get("displayName"), st=p.get("starter"), pos=(p.get("position") or {}).get("abbreviation"),
                      sub=bool(p.get("subbedIn") or p.get("subbedOut")), stats={x.get("name"): x.get("value") for x in p.get("stats", [])}) for p in r.get("roster", [])]) for r in su.get("rosters", [])]
    out["events"] = [dict(t=(k.get("type") or {}).get("text"), clk=(k.get("clock") or {}).get("displayValue"), team=(k.get("team") or {}).get("id"), goal=k.get("scoringPlay"), txt=(k.get("text") or "")[:120]) for k in su.get("keyEvents", [])]
    gi = su.get("gameInfo") or {}; v = gi.get("venue") or {}; out["venue"] = dict(name=v.get("fullName"), city=(v.get("address") or {}).get("city"), country=(v.get("address") or {}).get("country")); out["att"] = gi.get("attendance")
    out["weather"] = gi.get("weather"); out["officials"] = [o.get("displayName") for o in gi.get("officials", [])][:3]
    return out
d0 = datetime.strptime(START, "%Y-%m-%d"); d1 = datetime.strptime(END, "%Y-%m-%d")
for slug in SLUGS:
    rows = []; d = d0
    while d <= d1:
        e = min(d + timedelta(days=13), d1)
        sb = get(f"{B}/{slug}/scoreboard?dates={d:%Y%m%d}-{e:%Y%m%d}&limit=300")
        for ev in (sb or {}).get("events", []):
            if ev["status"]["type"].get("state") != "post": continue
            su = get(f"{B}/{slug}/summary?event={ev['id']}")
            if not su: continue
            r = compact(su); r.update(slug=slug, id=ev["id"], date=ev["date"]); rows.append(r)
            if SAMPLE and len(rows) == 1: print("SAMPLE KEYS", list(su.keys())); print("SAMPLE", json.dumps(r)[:2500])
        d = e + timedelta(days=1)
        if SAMPLE: break
    print(slug, len(rows), "matches"); 
    with gzip.open(f"data/espn/{slug}_{START}_{END}.jsonl.gz", "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
