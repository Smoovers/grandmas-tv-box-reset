"""Build + train win-probability models for NBA / NHL / MLB from sportsdataverse play-by-play."""
import sys, glob, time, joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, brier_score_loss
D="/home/claude/data"

def nba():
    cols=["game_id","season","season_type","home_score","away_score","qtr","end_game_seconds_remaining","end_quarter_seconds_remaining","home_team_spread","game_spread_available","game_play_number"]
    out=[]
    for f in sorted(glob.glob(D+"/nba/play_by_play_*.parquet")):
        d=pd.read_parquet(f,columns=[c for c in cols if c!="x"]).dropna(subset=["home_score","away_score","qtr"])
        d=d.sort_values(["game_id","game_play_number"])
        fin=d.groupby("game_id")[["home_score","away_score"]].last(); fin=fin[fin.home_score!=fin.away_score]
        d=d[d.game_id.isin(fin.index)]
        d["y"]=d.game_id.map((fin.home_score>fin.away_score).astype(int))
        d=d.iloc[::5]
        ot=(d.qtr>4).astype(int)
        sec=np.where(ot==1,d.end_quarter_seconds_remaining,d.end_game_seconds_remaining).clip(0,None)
        sp=pd.to_numeric(d.home_team_spread,errors="coerce")
        has=(d.game_spread_available.fillna(False).astype(bool)&sp.notna()).astype(int)
        X=pd.DataFrame({"sd":d.home_score-d.away_score,"sec":sec,"ot":ot,"spread":np.where(has==1,-sp.fillna(0),0),"has_sp":has,"qtr":d.qtr.clip(upper=5)})
        X["sd_sqrt"]=X.sd/np.sqrt(X.sec+60); X["season"]=d.season.values; X["gid"]=d.game_id.values; X["y"]=d.y.values; X["w"]=1.0
        out.append(X)
    return pd.concat(out,ignore_index=True), 2880

def nhl():
    cols=["game_id","season","home_score","away_score","game_seconds_remaining","period","home_skaters","away_skaters","empty_net","event_idx","period_type","season_type"]
    out=[]
    for f in sorted(glob.glob(D+"/nhl/play_by_play_*.parquet")):
        d=pd.read_parquet(f,columns=cols).dropna(subset=["home_score","away_score","game_seconds_remaining"])
        d=d.sort_values(["game_id","event_idx"])
        fin=d.groupby("game_id")[["home_score","away_score"]].last()
        d=d.merge(fin.rename(columns={"home_score":"fh","away_score":"fa"}),left_on="game_id",right_index=True)
        d=d.iloc[::4]
        ot=(d.period>3).astype(int)
        sec=np.where(ot==1,d.game_seconds_remaining.clip(lower=0), d.game_seconds_remaining.clip(lower=0))
        sk=(d.home_skaters.fillna(5)-d.away_skaters.fillna(5))
        X=pd.DataFrame({"sd":d.home_score-d.away_score,"sec":sec,"ot":ot,"sk_diff":sk,"period":d.period.clip(upper=5)})
        X["sd_sqrt"]=X.sd/np.sqrt(X.sec+60)
        X["season"]=(pd.to_numeric(d.season).values//10000); X["gid"]=d.game_id.values
        tie=(d.fh==d.fa).values
        X["y"]=np.where(tie,1,(d.fh>d.fa).astype(int).values); X["w"]=np.where(tie,0.5,1.0)
        X2=X[tie].copy(); X2["y"]=0; X2["w"]=0.5   # shootout games: half win / half loss
        out.append(pd.concat([X,X2]))
    return pd.concat(out,ignore_index=True), 3600

def mlb():
    cols=["game_pk","at_bat_index","inning","half_inning","away_score","home_score","outs","post_on_first_id","post_on_second_id","post_on_third_id","event_type"]
    out=[]
    for f in sorted(glob.glob(D+"/mlb/mlb_pbp_*.parquet")):
        d=pd.read_parquet(f,columns=cols).dropna(subset=["home_score","away_score","inning"])
        d["season"]=int(f.split("_")[-1].split(".")[0])
        d=d.sort_values(["game_pk","at_bat_index"])
        g=d.groupby("game_pk")
        fin=g[["home_score","away_score"]].last(); fin=fin[fin.home_score!=fin.away_score]
        # state BEFORE this plate appearance = previous row's post state
        for c in ["home_score","away_score","outs","post_on_first_id","post_on_second_id","post_on_third_id"]:
            d["p_"+c]=g[c].shift(1)
        first=d.p_home_score.isna()
        d.loc[first,["p_home_score","p_away_score","p_outs"]]=0
        d["half"]=(d.half_inning.astype(str).str.lower().str.startswith("bot")).astype(int)
        # new half-inning -> outs reset, bases empty
        newh=(g.half_inning.shift(1)!=d.half_inning)|(g.inning.shift(1)!=d.inning)
        d.loc[newh,"p_outs"]=0
        for c in ["post_on_first_id","post_on_second_id","post_on_third_id"]:
            d["p_"+c]=np.where(newh|first,0,d["p_"+c].notna()&(d["p_"+c]!=0)).astype(int) if True else 0
        d=d[d.game_pk.isin(fin.index)]
        d["y"]=d.game_pk.map((fin.home_score>fin.away_score).astype(int))
        X=pd.DataFrame({"sd":(d.p_home_score-d.p_away_score).values,"inning":d.inning.clip(upper=12).values,"half":d.half.values,
            "outs":d.p_outs.clip(upper=2).values,"b1":d.p_post_on_first_id.values,"b2":d.p_post_on_second_id.values,"b3":d.p_post_on_third_id.values})
        X["sd_inn"]=X.sd/np.sqrt((9-X.inning+1).clip(lower=0.5))
        X["season"]=d.season.values; X["gid"]=d.game_pk.values; X["y"]=d.y.values; X["w"]=1.0
        out.append(X)
    return pd.concat(out,ignore_index=True), None

def run(name, builder, test_from):
    t=time.time(); X,_=builder(); print(f"[{name}] built {len(X):,} rows, {X.gid.nunique():,} games, seasons {X.season.min()}-{X.season.max()} ({time.time()-t:.0f}s)",flush=True)
    feats=[c for c in X.columns if c not in("season","gid","y","w")]
    tr=X.season<test_from; te=~tr
    mk=lambda: HistGradientBoostingClassifier(max_iter=300,learning_rate=0.07,max_leaf_nodes=48,min_samples_leaf=300,l2_regularization=1.0,random_state=0)
    m=mk().fit(X.loc[tr,feats],X.loc[tr,"y"],sample_weight=X.loc[tr,"w"])
    p=m.predict_proba(X.loc[te,feats])[:,1]; y=X.loc[te,"y"].values; w=X.loc[te,"w"].values
    ll=log_loss(y,p,sample_weight=w); br=brier_score_loss(y,p,sample_weight=w)
    base=log_loss(y,np.full(len(y),np.average(y,weights=w)),sample_weight=w)
    print(f"[{name}] OUT-OF-TIME {test_from}+: {X[te].gid.nunique():,} games  logloss {ll:.4f}  brier {br:.4f}  (home-rate baseline {base:.4f})")
    bins=np.linspace(0,1,11); idx=np.digitize(p,bins[1:-1]); worst=0
    for b in range(10):
        s=idx==b
        if s.sum()>50:
            a=np.average(y[s],weights=w[s]); worst=max(worst,abs(p[s].mean()-a))
    print(f"[{name}] calibration: worst bucket gap {worst*100:.1f} pts")
    m=mk().fit(X[feats],X["y"],sample_weight=X["w"]); joblib.dump({"model":m,"feats":feats},f"{name}_wp.joblib",compress=3)
    print(f"[{name}] final model on {X.gid.nunique():,} games saved",flush=True)
if __name__=="__main__":
    which=sys.argv[1]
    {"nba":lambda:run("nba",nba,2023),"nhl":lambda:run("nhl",nhl,2023),"mlb":lambda:run("mlb",mlb,2023)}[which]()
