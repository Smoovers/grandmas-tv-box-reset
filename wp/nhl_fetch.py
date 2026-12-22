"""Fetch per-game NHL linescore + goalie lines from sportsdataverse raw json. Usage: nhl_fetch.py <schedule dir> <out json>"""
import sys, json, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
D,OUT=sys.argv[1],sys.argv[2]
S=pd.concat([pd.read_parquet(f"{D}/ns{y}.parquet",columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in range(2023,2028)])
S=S[S.game_type=="R"].drop_duplicates("game_id"); S=S[S.season>=2025].sample(n=min(900,len(S)),random_state=1)
def get(g):
    try:
        d=requests.get(f"https://raw.githubusercontent.com/sportsdataverse/fastRhockey-nhl-raw/main/nhl/json/final/{g}.json",timeout=30).json()
        ls=[(p["periodDescriptor"]["number"],p["periodDescriptor"]["periodType"],p["home"],p["away"]) for p in d["linescore"]["byPeriod"]]
        gl=[(x["home_away"],x["player_id"],x.get("save_shots_against"),x.get("started")) for x in d.get("goalie_stats",[])]
        return int(g),{"ls":ls,"g":gl}
    except Exception as e: return int(g),None
with ThreadPoolExecutor(24) as ex: R=dict(ex.map(get,S.game_id.tolist()))
print("games",len(S),"ok",sum(v is not None for v in R.values()))
json.dump(R,open(OUT,"w"))
