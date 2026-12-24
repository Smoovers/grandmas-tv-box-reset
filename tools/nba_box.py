"""Dump tonight's NBA final/live player box scores from the NBA's own CDN (not ESPN). Read-only. Runs in Actions -> data/nba_box_today.json"""
import json, urllib.request, time, datetime
H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Referer": "https://www.nba.com/"}
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30))
        except Exception as e: err = e; time.sleep(2)
    print("fail", u[:100], str(err)[:80]); return {}
sb = get("https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json").get("scoreboard", {})
print("scoreboard date", sb.get("gameDate"), "games", len(sb.get("games", [])))
out = {"_at": datetime.datetime.utcnow().isoformat() + "Z", "date": sb.get("gameDate"), "games": []}
for g in sb.get("games", []):
    b = get(f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{g['gameId']}.json").get("game", {})
    rec = {"id": g["gameId"], "status": g.get("gameStatusText"), "code": g.get("gameCode"), "home": g["homeTeam"]["teamTricode"], "away": g["awayTeam"]["teamTricode"], "hs": g["homeTeam"]["score"], "as": g["awayTeam"]["score"], "players": []}
    for side in ("homeTeam", "awayTeam"):
        for p in b.get(side, {}).get("players", []):
            s = p.get("statistics", {})
            rec["players"].append({"name": p["name"], "team": b[side]["teamTricode"], "status": p.get("status"), "starter": p.get("starter"), "min": s.get("minutesCalculated") or s.get("minutes"), "pts": s.get("points"), "reb": s.get("reboundsTotal"), "ast": s.get("assists"), "fg3m": s.get("threePointersMade")})
    out["games"].append(rec); print(rec["code"], rec["status"], rec["as"], rec["hs"], len(rec["players"]))
json.dump(out, open("data/nba_box_today.json", "w"))
