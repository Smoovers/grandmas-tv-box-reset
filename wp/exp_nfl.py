"""Does coach-aware team strength / in-game evidence improve NFL win probability beyond score+clock+spread?
Every variant is trained on seasons <=2022 and scored on 2023-26 games it never saw."""
import glob, sys, numpy as np, pandas as pd, joblib, json, time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
cols=["game_id","season","season_type","week","home_team","away_team","posteam","game_seconds_remaining","qtr","down","ydstogo","yardline_100",
 "score_differential","posteam_timeouts_remaining","defteam_timeouts_remaining","play_type","spread_line","result","epa","yards_gained","interception","fumble_lost","home_coach","away_coach","sack"]
fr=[pd.read_csv(f,usecols=lambda c:c in cols,low_memory=False) for f in sorted(glob.glob("/home/claude/data/nfl/pbp_*.csv.gz"))]
df=pd.concat(fr,ignore_index=True); df=df[df.result.notna()&(df.result!=0)].reset_index(drop=True)
df["y"]=(df.result>0).astype(int)
scr=df.play_type.isin(["pass","run"])|(df.sack==1)
df["to"]=((df.interception==1)|(df.fumble_lost==1)).astype(int)
df["is_home_off"]=(df.posteam==df.home_team)
# ---- team ratings entering each game (EWMA of EPA/play, carried across seasons with coach-aware shrink)
g=df[scr&df.posteam.notna()].groupby(["game_id","posteam"]).agg(off=("epa","mean"),n=("epa","size")).reset_index()
meta=df.drop_duplicates("game_id")[["game_id","season","week","home_team","away_team","home_coach","away_coach"]]
g=g.merge(meta,on="game_id"); g["opp"]=np.where(g.posteam==g.home_team,g.away_team,g.home_team)
dfa=g[["game_id","posteam","off"]].rename(columns={"posteam":"opp","off":"def_allowed"})
g=g.merge(dfa,on=["game_id","opp"],how="left")
g["coach"]=np.where(g.posteam==g.home_team,g.home_coach,g.away_coach)
g=g.sort_values(["season","week","game_id"]).reset_index(drop=True)
A=0.20; same_carry,new_carry=0.5,0.2
state={}; rows=[]
for r in g.itertuples(index=False):
    s=state.get(r.posteam)
    if s is None: s=dict(off=0.0,deff=0.0,coach=r.coach,season=r.season,games=0)
    if s["season"]!=r.season:                                   # new season: carry some of last year's rating
        c=same_carry if s["coach"]==r.coach else new_carry
        s["off"]*=c; s["deff"]*=c; s["season"]=r.season
        if s["coach"]!=r.coach: s["games"]=0
    if s["coach"]!=r.coach: s["off"]*=new_carry; s["deff"]*=new_carry; s["games"]=0   # mid-season coaching change
    s["coach"]=r.coach
    rows.append((r.game_id,r.posteam,s["off"],s["deff"],s["games"]))   # rating BEFORE this game
    o=0.0 if pd.isna(r.off) else r.off; d=0.0 if pd.isna(r.def_allowed) else r.def_allowed
    s["off"]=(1-A)*s["off"]+A*o; s["deff"]=(1-A)*s["deff"]+A*d; s["games"]+=1; state[r.posteam]=s
R=pd.DataFrame(rows,columns=["game_id","team","off","deff","gms"])
gm=meta.merge(R.rename(columns={"team":"home_team","off":"h_off","deff":"h_def","gms":"h_gms"}),on=["game_id","home_team"],how="left")
gm=gm.merge(R.rename(columns={"team":"away_team","off":"a_off","deff":"a_def","gms":"a_gms"}),on=["game_id","away_team"],how="left")
gm["rating_diff"]=(gm.h_off-gm.h_def)-(gm.a_off-gm.a_def); gm["h_new"]=gm.h_gms.clip(upper=17); gm["a_new"]=gm.a_gms.clip(upper=17)
df=df.merge(gm[["game_id","rating_diff","h_new","a_new","h_off","h_def","a_off","a_def"]],on="game_id",how="left")
# ---- in-game evidence BEFORE each play
def cum(v):
    return df.assign(_v=v).groupby("game_id")["_v"].cumsum()-v
sc=scr.values
for side,flag in (("h",df.is_home_off.values),("a",~df.is_home_off.values&df.posteam.notna().values)):
    m=sc&flag
    df[f"{side}_plays"]=cum(np.where(m,1,0)); df[f"{side}_yds"]=cum(np.where(m,df.yards_gained.fillna(0),0))
    df[f"{side}_epa"]=cum(np.where(m,df.epa.fillna(0),0)); df[f"{side}_to"]=cum(np.where(flag&(df.to==1),1,0))
K=12
df["ypp_diff"]=(df.h_yds+5.4*K)/(df.h_plays+K)-(df.a_yds+5.4*K)/(df.a_plays+K)
df["to_diff"]=df.a_to-df.h_to
df["epa_diff"]=df.h_epa/(df.h_plays+K)-df.a_epa/(df.a_plays+K)
# ---- base features (home perspective)
d=df[df.posteam.notna()&df.game_seconds_remaining.notna()&df.score_differential.notna()].copy()
hp=d.is_home_off.astype(int); sd=np.where(hp==1,d.score_differential,-d.score_differential); sec=d.game_seconds_remaining.clip(lower=0)
X=pd.DataFrame({"sd":sd,"sec":sec,"sd_sqrt":sd/np.sqrt(sec+30),"spread":d.spread_line.fillna(0),"down":d.down.fillna(0),"ytg":d.ydstogo.fillna(0),"yl":d.yardline_100.fillna(50),
 "home_poss":hp,"to_home":np.where(hp==1,d.posteam_timeouts_remaining,d.defteam_timeouts_remaining),"to_away":np.where(hp==1,d.defteam_timeouts_remaining,d.posteam_timeouts_remaining),
 "half":(sec<=1800).astype(int),"ot":(d.qtr>=5).astype(int)},index=d.index).fillna({"to_home":3,"to_away":3})
base=list(X.columns)
for c in ["rating_diff","h_new","a_new","ypp_diff","to_diff","epa_diff"]: X[c]=d[c].values
y=d.y.values; tr=(d.season<=2022).values; te=~tr; secv=sec.values
variants={"A base (score,clock,situation,spread)":base,
 "B + team ratings (coach-aware)":base+["rating_diff","h_new","a_new"],
 "C + in-game yds/play & turnovers":base+["ypp_diff","to_diff"],
 "D + ratings + in-game yds/turnovers":base+["rating_diff","h_new","a_new","ypp_diff","to_diff"],
 "E (ceiling, needs EPA) ratings + in-game EPA":base+["rating_diff","h_new","a_new","ypp_diff","to_diff","epa_diff"]}
res={}
for name,f in variants.items():
    t=time.time(); m=HistGradientBoostingClassifier(max_iter=350,learning_rate=0.06,max_leaf_nodes=48,min_samples_leaf=200,l2_regularization=1.0,random_state=0).fit(X.loc[tr,f],y[tr])
    p=m.predict_proba(X.loc[te,f])[:,1]; yt=y[te]; res[name]=(m,f)
    ll=log_loss(yt,p); parts=[]
    for lo,hi in [(0,900),(900,1800),(1800,2700),(2700,3601)]:
        s=(secv[te]>=lo)&(secv[te]<hi); parts.append(log_loss(yt[s],p[s]))
    print(f"{name:52s} logloss {ll:.4f} | by game time left 0-15m {parts[0]:.4f}  15-30m {parts[1]:.4f}  30-45m {parts[2]:.4f}  45-60m {parts[3]:.4f}",flush=True)
print("test games",d[te].game_id.nunique())
df.to_pickle("/home/claude/data/nfl_feat.pkl") if False else None
json.dump({"ratings_note":"A=0.2 EWMA EPA/play; carry 0.5 same coach, 0.2 new coach"},open("ratings_meta.json","w"))
