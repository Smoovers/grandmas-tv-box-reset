"""NBA props v2 = v1 (GBM+lost minutes, NB) + Platt recalibration fit on the season before test (model trained < S-1, scored on S-1). Test S=2026,2027.
GUESSES written BEFORE running v2 (after seeing v1 points top bin said 88 hit 69):
6. Platt (logit slope/intercept per stat, fit on S-1 held-out) improves points log loss >=0.003 OOT. 
7. Rebounds/assists/3PM gain <0.001 (already calibrated within 3 pts).
8. A mu-dependent NB alpha (per mu tercile) improves points >=0.001.
(v1 results: GBM+lost beats plain last-10 by +0.020 pts, +0.026 reb, +0.030 ast, +0.029 3PM, all CIs clear of 0; points top bin over-confident.)
NBA props sim v1 (points, rebounds, assists, 3PM). Usage: props_nba_v2.py <dir with pb<YEAR>.parquet>
Data: sportsdataverse espn_nba_player_boxscores (season = end year; 2025 = 2024-25). REG season only. Walk-forward: train seasons < S, test S in 2025,2026,2027.
GUESSES written BEFORE running:
1. A GBM mean (EWM stat/minutes, rest, home, opp, teammate-minutes-out) beats a plain last-10 average on over/under log loss by >=0.003 for points. 
2. Rebounds and assists (lower-count) gain less than points (<0.003) ; 3PM (lowest count, high variance) gains ~0.
3. Teammate-out minutes (lost rotation minutes) adds >=0.001 over the same GBM without it for points.
4. NB dispersion calibrates: top bin (>=0.8) within 4 pts of hit rate.
5. Starters/minutes: a player's minutes are the dominant feature: GBM on minutes-only features gets >=70% of the total gain.
Lines: 5 per player-game: floor(base)+.5 + {-2,-1,0,1,2} (base = last-10 avg; same lines for both models). Log loss on over."""
import sys,numpy as np,pandas as pd
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor as H
D=sys.argv[1];rng=np.random.default_rng(0)
d=pd.concat([pd.read_parquet(f"{D}/pb{y}.parquet") for y in range(2022,2028)])
d=d[d.season_type==2].copy();d["min"]=pd.to_numeric(d.minutes,errors="coerce")
d=d[(d.did_not_play==False)&(d["min"]>0)].copy()
d["game_date"]=pd.to_datetime(d.game_date);d=d.sort_values(["athlete_id","game_date","game_id"]).reset_index(drop=True)
d["home"]=(d.home_away=="home").astype(int);d["three"]=d.three_point_field_goals_made
STATS={"points":"points","rebounds":"rebounds","assists":"assists","fg3m":"three"}
g=d.groupby("athlete_id")
def sh(c,f): return g[c].transform(lambda s:f(s.shift(1)))
d["gp"]=g.cumcount()
d["rest"]=(d.game_date-g.game_date.shift(1)).dt.days.clip(upper=10)
d["m_ewm"]=sh("min",lambda s:s.ewm(alpha=.2).mean());d["m10"]=sh("min",lambda s:s.rolling(10,min_periods=5).mean());d["m3"]=sh("min",lambda s:s.rolling(3,min_periods=2).mean())
d["start_r"]=sh("starter",lambda s:s.astype(float).rolling(10,min_periods=3).mean())
for k,c in STATS.items():
    d[k+"_a10"]=sh(c,lambda s:s.rolling(10,min_periods=5).mean());d[k+"_ewm"]=sh(c,lambda s:s.ewm(alpha=.12).mean())
    d[k+"_a30"]=sh(c,lambda s:s.rolling(30,min_periods=10).mean())
    d[k+"_pm"]=d[k+"_ewm"]/d.m_ewm.clip(lower=5)
# teammates out: players in team's previous game with m_ewm>=18 who are absent now
d["tg"]=d.team_id.astype(str)+"_"+d.game_id.astype(str)
tg=d[["team_id","game_id","game_date"]].drop_duplicates().sort_values(["team_id","game_date","game_id"])
tg["prev"]=tg.groupby("team_id").game_id.shift(1)
prev=d[["team_id","game_id","athlete_id","m_ewm"]].rename(columns={"game_id":"prev","m_ewm":"pm"})
pm=tg.merge(prev,on=["team_id","prev"],how="inner")
pm=pm[pm.pm>=18]
pr=d[["game_id","team_id","athlete_id"]].assign(here=1)
pm=pm.merge(pr,on=["game_id","team_id","athlete_id"],how="left")
out=pm[pm.here.isna()].groupby(["team_id","game_id"]).agg(lost_min=("pm","sum"),n_out=("pm","size")).reset_index()
d=d.merge(out,on=["team_id","game_id"],how="left");d[["lost_min","n_out"]]=d[["lost_min","n_out"]].fillna(0)
# opp allowed (team-level rolling of points allowed per game) and team pace proxy
tm=d.groupby(["team_id","game_id","game_date"]).agg(pts=("points","sum"),opp=("opponent_team_score","first")).reset_index().sort_values(["team_id","game_date"])
tm["off10"]=tm.groupby("team_id").pts.transform(lambda s:s.shift(1).rolling(10,min_periods=4).mean());tm["def10"]=tm.groupby("team_id").opp.transform(lambda s:s.shift(1).rolling(10,min_periods=4).mean())
d=d.merge(tm[["team_id","game_id","off10"]],on=["team_id","game_id"],how="left").merge(tm[["team_id","game_id","def10"]].rename(columns={"team_id":"opponent_team_id","def10":"opp_def10"}),on=["opponent_team_id","game_id"],how="left")
d=d.merge(tm[["team_id","game_id","off10"]].rename(columns={"team_id":"opponent_team_id","off10":"opp_off10"}),on=["opponent_team_id","game_id"],how="left")
d["pos_g"]=(d.athlete_position_abbreviation=="G").astype(int);d["pos_c"]=(d.athlete_position_abbreviation=="C").astype(int)
base=["gp","rest","m_ewm","m10","m3","start_r","home","pos_g","pos_c","off10","opp_def10","opp_off10"]
d=d.dropna(subset=["m_ewm","m10","points_a10"]).reset_index(drop=True)
print("player-games",len(d),d.groupby("season").size().to_dict(),flush=True)
def fit_alpha(y,mu):  # NB: var=mu+a mu^2 by moments
    r=((y-mu)**2-mu).sum()/(mu**2).sum();return max(r,1e-3)
def pover(mu,a,L):  # P(Y>L), L=x.5
    n=1/a;p=n/(n+mu);return nbinom.sf(np.floor(L),n,p)
def ll(y,p):
    p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))

from sklearn.linear_model import LogisticRegression
def lg(p): p=np.clip(p,1e-4,1-1e-4);return np.log(p/(1-p))
def fitmodel(tr,fs,y):
    return H(loss="poisson",max_iter=250,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=1.0,random_state=0).fit(tr[fs],y)
def alpha_tier(y,mu,mu_te,q=(1/3,2/3)):
    cuts=np.quantile(mu,q);a=[fit_alpha(y[(mu>=lo)&(mu<hi)],mu[(mu>=lo)&(mu<hi)]) for lo,hi in zip([-1,*cuts],[*cuts,1e9])]
    idx=np.searchsorted(cuts,mu_te);return np.array(a)[idx]
res=[]
for k,c in STATS.items():
    Y=c if k!="fg3m" else "three"
    fs=base+[k+"_a10",k+"_ewm",k+"_a30",k+"_pm","lost_min","n_out"]
    for S in [2026,2027]:
        tr=d[d.season<S];te=d[d.season==S].copy();tr0=d[d.season<S-1];cal=d[d.season==S-1]
        m0=fitmodel(tr0,fs,tr0[Y].values);mu0=m0.predict(tr0[fs]);a0=fit_alpha(tr0[Y].values,mu0)
        m=fitmodel(tr,fs,tr[Y].values);mu=m.predict(tr[fs]);a1=fit_alpha(tr[Y].values,mu)
        te["mu"]=m.predict(te[fs]);cal=cal.assign(mu=m0.predict(cal[fs]))
        # tier alpha fit on S-1 held-out (model trained <S-1) applied to test
        at_te=alpha_tier(cal[Y].values,cal.mu.values,te.mu.values) if False else None
        cuts=np.quantile(cal.mu.values,(1/3,2/3));ac=[]
        for lo,hi in zip([-1,*cuts],[*cuts,1e9]):
            mk=(cal.mu.values>=lo)&(cal.mu.values<hi);ac.append(fit_alpha(cal[Y].values[mk],cal.mu.values[mk]))
        a_te=np.array(ac)[np.searchsorted(cuts,te.mu.values)]
        a_h=fit_alpha(cal[Y].values,cal.mu.values)   # single alpha fit on held-out S-1
        # Platt: build cal props with lines like test
        Lc=[];yc=[];pc=[]
        for off in [-2,-1,0,1,2]:
            L=np.maximum(np.floor(cal[k+"_a10"].values)+.5+off,.5);Lc.append(L);yc.append((cal[Y].values>L).astype(float));pc.append(pover(cal.mu.values,a0,L))
        pc=np.concatenate(pc);yc=np.concatenate(yc)
        pl=LogisticRegression(C=1e6).fit(lg(pc).reshape(-1,1),yc)
        for off in [-2,-1,0,1,2]:
            L=np.maximum(np.floor(te[k+"_a10"].values)+.5+off,.5);y=(te[Y].values>L).astype(float)
            p1=pover(te.mu.values,a1,L)
            res.append(pd.DataFrame({"stat":k,"S":S,"game":te.game_id.values,"y":y,"p1":p1,"pH":pover(te.mu.values,a_h,L),"pT":pover(te.mu.values,a_te,L),
               "pPl":pl.predict_proba(lg(p1).reshape(-1,1))[:,1]}))
        print(k,S,"alpha train",round(a1,3),"heldout",round(a_h,3),"tiers",np.round(ac,3),"platt slope/int",round(pl.coef_[0][0],3),round(pl.intercept_[0],3),flush=True)
R=pd.concat(res)
def boot(df,a,b,n=1000):
    x=df.assign(dl=ll(df.y.values,df[a].values)-ll(df.y.values,df[b].values)).groupby("game").dl.agg(["sum","count"])
    s=x["sum"].values;cn=x["count"].values;idx=rng.integers(0,len(x),(n,len(x)));bs=s[idx].sum(1)/cn[idx].sum(1)
    return s.sum()/cn.sum(),np.percentile(bs,2.5),np.percentile(bs,97.5)
for k in STATS:
    r=R[R.stat==k];print(f"\n== {k} n={len(r)} games={r.game.nunique()}  ll v1 {ll(r.y.values,r.p1.values).mean():.4f}")
    for nm,a,b in [("held-out alpha","p1","pH"),("tier alpha","p1","pT"),("Platt","p1","pPl")]:
        g_,lo,hi=boot(r,a,b);print(f"  {nm} vs v1: gain {g_:+.4f} (CI {lo:+.4f}..{hi:+.4f})")
    for p in ["p1","pPl"]:
        t=r.assign(b=pd.cut(r[p],[0,.2,.4,.6,.8,1.0])).groupby("b",observed=True).agg(n=("y","size"),said=(p,"mean"),hit=("y","mean"));print(p);print(t.round(3).to_string())
