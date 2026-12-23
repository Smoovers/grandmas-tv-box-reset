"""Fetch NHL goal timelines (period, type, secs, scores, strength, modifier) + final period type for reg-season games; writes json cache. Usage: nhl_goals_fetch.py <sched dir> <out json>"""
import sys, os, json, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
D, OUT = sys.argv[1], sys.argv[2]
S = pd.concat([pd.read_parquet(f"{D}/nhl_schedule_{y}.parquet") for y in (2025, 2026, 2027) if os.path.exists(f"{D}/nhl_schedule_{y}.parquet")])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
def get(g):
    for _ in range(3):
        try:
            d = requests.get(f"https://raw.githubusercontent.com/sportsdataverse/fastRhockey-nhl-raw/main/nhl/json/final/{g}.json", timeout=60).json()
            goals = []
            for p in d.get("scoring", []):
                pn = p["periodDescriptor"]["number"]; pt = p["periodDescriptor"]["periodType"]
                for x in p["goals"]:
                    mm, ss = x["timeInPeriod"].split(":"); goals.append((pn, pt, int(mm)*60+int(ss), x["homeScore"], x["awayScore"], x.get("strength"), x.get("goalModifier"), x.get("teamAbbrev") if isinstance(x.get("teamAbbrev"), str) else None))
            return int(g), dict(goals=goals, last=d["linescore"]["byPeriod"][-1]["periodDescriptor"]["periodType"])
        except Exception: pass
    return int(g), None
with ThreadPoolExecutor(32) as ex: R = dict(ex.map(get, S.game_id.tolist()))
meta = {int(r.game_id): dict(season=int(r.season), home=r.home_team_abbr, away=r.away_team_abbr, hs=int(r.home_score), as_=int(r.away_score)) for r in S.itertuples()}
for k, v in R.items():
    if v: v.update(meta[k])
json.dump(R, open(OUT, "w")); print("ok", sum(v is not None for v in R.values()), "of", len(R))
