"""Fetch goalie lines (starter, shots against, goals against) for every finished NHL regular-season game 2024-25+. Usage: nhl_goalie_fetch.py <schedule dir> <out json>"""
import sys, json, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
D,OUT=sys.argv[1],sys.argv[2]
S=pd.concat([pd.read_parquet(f"{D}/ns{y}.parquet",columns=["game_id","game_type","home_score","away_score"]) for y in range(2025,2028)])
S=S[(S.game_type=="R")].dropna(subset=["home_score"]).drop_duplicates("game_id")
def get(g):
    for _ in range(3):
        try:
            d=requests.get(f"https://raw.githubusercontent.com/sportsdataverse/fastRhockey-nhl-raw/main/nhl/json/final/{g}.json",timeout=60).json()
            return int(g),[(x["home_away"],x["player_id"],x.get("shots_against"),x.get("goals_against"),bool(x.get("starter"))) for x in d.get("goalie_stats",[])]
        except Exception: pass
    return int(g),None
with ThreadPoolExecutor(32) as ex: R=dict(ex.map(get,S.game_id.tolist()))
print("games",len(S),"ok",sum(v is not None for v in R.values()))
json.dump(R,open(OUT,"w"))
