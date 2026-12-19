"""Train NFL model on data BEFORE 2026-12-01 only, then compute its win prob at every December play (with wall-clock)."""
import glob, json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from features import make
CUT="2026-12-01"
cols=["game_id","game_date","season","season_type","week","home_team","away_team","posteam","game_seconds_remaining","qtr","down","ydstogo","yardline_100",
 "score_differential","posteam_timeouts_remaining","defteam_timeouts_remaining","play_type","spread_line","result","time_of_day","desc"]
d=pd.read_csv("/home/claude/data/nfl/pbp_2026.csv.gz",usecols=cols,low_memory=False)
dec_ids=set(d[d.game_date>=CUT].game_id)
print("december games held out:",len(dec_ids))
allp=pd.read_pickle("/home/claude/data/nfl_all.pkl")
tr=allp[~allp.game_id.isin(dec_ids)]
tr=tr[tr.posteam.notna()&tr.game_seconds_remaining.notna()&tr.score_differential.notna()&(tr.result!=0)&tr.result.notna()]
print("training games",tr.game_id.nunique())
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.06,max_leaf_nodes=48,min_samples_leaf=200,l2_regularization=1.0,random_state=0).fit(make(tr),(tr.result>0).astype(int))
t=d[d.game_id.isin(dec_ids)&d.posteam.notna()&d.score_differential.notna()&d.game_seconds_remaining.notna()&d.time_of_day.notna()].copy()
t["wp"]=m.predict_proba(make(t))[:,1]
t=t.sort_values(["game_id","time_of_day"])
meta=d[d.game_id.isin(dec_ids)].drop_duplicates("game_id")[["game_id","game_date","home_team","away_team","result","spread_line"]]
meta.to_csv("../backtest/nfl_games.csv",index=False)
t[["game_id","time_of_day","wp","game_seconds_remaining","score_differential","posteam","home_team"]].round(4).to_csv("../backtest/nfl_timeline.csv",index=False)
print("timeline rows",len(t)); print(t.groupby("game_id").wp.agg(["first","last"]).head(5))
