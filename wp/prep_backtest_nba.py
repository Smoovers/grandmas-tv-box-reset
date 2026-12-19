import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
import multi
D="/home/claude/data/nba/play_by_play_2027.parquet"
cols=["game_id","season","game_date","home_score","away_score","qtr","end_game_seconds_remaining","end_quarter_seconds_remaining","home_team_spread","game_spread_available","game_play_number","wallclock","home_team_name","home_team_mascot","away_team_name","away_team_mascot"]
d=pd.read_parquet(D,columns=cols).dropna(subset=["home_score","away_score","qtr","wallclock"])
d["gd"]=pd.to_datetime(d.game_date); dec=set(d[d.gd>="2026-12-01"].game_id); print("Dec games",len(dec))
X,_=multi.nba(); tr=X[~X.gid.isin(dec)]; print("training games",tr.gid.nunique())
feats=[c for c in X.columns if c not in("season","gid","y","w")]
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.07,max_leaf_nodes=48,min_samples_leaf=300,l2_regularization=1.0,random_state=0).fit(tr[feats],tr.y)
t=d[d.game_id.isin(dec)].sort_values(["game_id","game_play_number"]).copy()
ot=(t.qtr>4).astype(int); sec=np.where(ot==1,t.end_quarter_seconds_remaining,t.end_game_seconds_remaining).clip(0,None)
sp=pd.to_numeric(t.home_team_spread,errors="coerce"); has=(t.game_spread_available.fillna(False).astype(bool)&sp.notna()).astype(int)
F=pd.DataFrame({"sd":t.home_score-t.away_score,"sec":sec,"ot":ot,"spread":np.where(has==1,sp.fillna(0),0),"has_sp":has,"qtr":t.qtr.clip(upper=5)}); F["sd_sqrt"]=F.sd/np.sqrt(F.sec+60)
t["wp"]=m.predict_proba(F[feats])[:,1]; t["sd"]=F.sd.values; t["sec"]=sec
fin=t.groupby("game_id").agg(date=("game_date","first"),hs=("home_score","last"),as_=("away_score","last"),hn=("home_team_name","first"),hm=("home_team_mascot","first"),an=("away_team_name","first"),am=("away_team_mascot","first"),sp=("home_team_spread","first"))
fin["home_full"]=fin.hn+" "+fin.hm; fin["away_full"]=fin.an+" "+fin.am; fin["result"]=fin.hs-fin.as_
fin.reset_index()[["game_id","date","home_full","away_full","result","sp"]].to_csv("../backtest/nba_games.csv",index=False)
t[["game_id","wallclock","wp","sec","sd"]].round(4).to_csv("../backtest/nba_timeline.csv",index=False)
print("timeline rows",len(t),"games",fin.shape[0]); print(fin[["home_full","away_full","result","sp"]].head(3).to_string())
