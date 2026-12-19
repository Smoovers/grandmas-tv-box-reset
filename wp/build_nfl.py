"""Build NFL play-level training table from nflverse pbp (1999-present)."""
import sys, glob, pandas as pd, numpy as np
src = sys.argv[1]; out = sys.argv[2]
cols = ["game_id","season","season_type","week","home_team","away_team","posteam","defteam","game_seconds_remaining",
        "qtr","down","ydstogo","yardline_100","score_differential","posteam_timeouts_remaining","defteam_timeouts_remaining",
        "home_score","away_score","play_type","spread_line","total_line","game_half","wp","result","home_wp","away_wp"]
fr=[]
for f in sorted(glob.glob(src+"/pbp_*.csv.gz")):
    d = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
    fr.append(d)
df = pd.concat(fr, ignore_index=True)
print("rows", len(df), "games", df.game_id.nunique())
print(df.groupby("season").game_id.nunique().to_string())
df.to_pickle(out)
