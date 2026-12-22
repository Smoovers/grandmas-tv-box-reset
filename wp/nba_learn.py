"""NBA learn-the-game: rest/B2B, closing-spread calibration, Elo+rest vs market. Data: sportsdataverse (schedules + pbp spreads).
Usage: python3 wp/nba_learn.py <dir with s20XX.parquet and p20XX.parquet>"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
D=sys.argv[1]; YRS=range(2022,2028)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","season","season_type","home_id","away_id","home_score","away_score","status_type_completed"]) for y in YRS])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=[]
for y in YRS:
    p=pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"])
    p=p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"])
    sp.append(p.groupby("game_id").home_team_spread.first().reset_index())
sp=pd.concat(sp); S=S.merge(sp,on="game_id",how="left"); S["game_date"]=pd.to_datetime(S.game_date)
S=S.sort_values(["game_date","game_id"]).reset_index(drop=True); S["m"]=S.home_score-S.away_score
# rest days + Elo (pre-game, sequential)
last={}; elo={}; K=18; HFA=60; rows=[]
for r in S.itertuples():
    h,a=r.home_id,r.away_id
    rh=(r.game_date-last[h]).days if h in last else 7; ra=(r.game_date-last[a]).days if a in last else 7
    eh,ea=elo.get(h,1500),elo.get(a,1500)
    rows.append((eh-ea,min(rh,5),min(ra,5)))
    pw=1/(1+10**(-(eh-ea+HFA)/400)); res=1.0 if r.m>0 else 0.0
    mov=np.log(abs(r.m)+1)  # margin scaling
    d=K*(res-pw)*mov
    elo[h]=eh+d; elo[a]=ea-d; last[h]=last[a]=r.game_date
S[["edif","rest_h","rest_a"]]=rows
# season regression of Elo toward mean at new season
S["b2b_h"]=(S.rest_h==1).astype(int); S["b2b_a"]=(S.rest_a==1).astype(int)
S["y"]=(S.m>0).astype(int)
S.to_pickle(f"{D}/nba_all.pkl")
M=S.dropna(subset=["home_team_spread"]).copy()  # spread: home expected margin (positive=home favoured)? check sign
print("games",len(S),"with spread",len(M))
print("corr(m,sp)",np.corrcoef(M.m,M.home_team_spread)[0,1])
sgn=1 if np.corrcoef(M.m,M.home_team_spread)[0,1]>0 else -1
M["exp"]=sgn*M.home_team_spread; M["res"]=M.m-M.exp
print("G1/G3 resid vs spread: mean %.2f sd %.2f se %.2f"%(M.res.mean(),M.res.std(),M.res.std()/len(M)**.5))
for s,g in M.groupby("season"): print(" season",s,len(g),"resid mean %.2f sd %.2f"%(g.res.mean(),g.res.std()),"home win %.3f"%g.y.mean())
# G rest effect: raw and residual vs spread
def grp(cond,name):
    g=M[cond]
    print(f"{name:34s} n={len(g):5d} raw margin {g.m.mean():6.2f}  resid vs spread {g.res.mean():6.2f} +/- {g.res.std()/max(len(g),1)**.5:.2f}  exp margin {g.exp.mean():6.2f}")
grp((M.b2b_h==1)&(M.b2b_a==0),"home B2B, away rested")
grp((M.b2b_h==0)&(M.b2b_a==1),"away B2B, home rested")
grp((M.b2b_h==1)&(M.b2b_a==1),"both B2B")
grp((M.b2b_h==0)&(M.b2b_a==0),"neither B2B")
grp((M.rest_h>=3)&(M.rest_a<=1),"home 3+ rest, away B2B")
# G2 spread calibration: favorite win prob by spread bucket vs normal(sd)
sd=M.res.std(); M["pm"]=norm.cdf(M.exp/sd)
M["bk"]=pd.cut(M.exp,[-40,-10,-6,-3,0,3,6,10,40])
print("spread bucket: n, home win actual, spread-implied (normal sd %.1f)"%sd)
print(M.groupby("bk",observed=True).agg(n=("y","size"),act=("y","mean"),imp=("pm","mean")).round(3))
# G4 out-of-time: train seasons <=2025 (2024-25), test 2026+2027
tr=M[M.season<=2025]; te=M[M.season>=2026]
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
def br(p,y): return np.mean((p-y)**2)
res={}
# market: normal cdf with sd fitted on train
sdt=tr.res.std(); res["market(spread, sd train)"]=norm.cdf(te.exp/sdt)
X=lambda d: np.c_[d.edif/100, d.b2b_h, d.b2b_a]
m1=LogisticRegression(C=10).fit(np.c_[tr.edif/100],tr.y); res["Elo only"]=m1.predict_proba(np.c_[te.edif/100])[:,1]
m2=LogisticRegression(C=10).fit(X(tr),tr.y); res["Elo + b2b"]=m2.predict_proba(X(te))[:,1]; print("b2b coefs (elo,b2b_h,b2b_a):",m2.coef_.round(3))
Z=lambda d: np.c_[d.exp/10, d.edif/100, d.b2b_h, d.b2b_a]
m3=LogisticRegression(C=10).fit(Z(tr),tr.y); res["spread + Elo + b2b"]=m3.predict_proba(Z(te))[:,1]; print("market+ coefs (spread/10,elo/100,b2b_h,b2b_a):",m3.coef_.round(3))
m4=LogisticRegression(C=10).fit(np.c_[tr.exp/10],tr.y); res["spread logistic"]=m4.predict_proba(np.c_[te.exp/10])[:,1]
yt=te.y.values; base=ll(np.full(len(te),tr.y.mean()),yt)
print("TEST n=%d base-rate logloss %.4f"%(len(te),base))
boot=np.random.default_rng(0); idx=[boot.integers(0,len(te),len(te)) for _ in range(500)]
mk=res["market(spread, sd train)"]
for k,p in res.items():
    d=[ (-(yt[i]*np.log(np.clip(p[i],1e-4,1))+(1-yt[i])*np.log(np.clip(1-p[i],1e-4,1))) + (yt[i]*np.log(np.clip(mk[i],1e-4,1))+(1-yt[i])*np.log(np.clip(1-mk[i],1e-4,1)))).mean() for i in idx]
    print(f"{k:28s} logloss {ll(p,yt):.4f} brier {br(p,yt):.4f}  vs market diff {np.mean(d):+.4f} CI [{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]")
