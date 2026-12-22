"""NFL learn-the-game on nflverse games.csv (closing spread/moneyline). Guesses written before looking (see EXPERIMENT_LOG)."""
import sys, numpy as np, pandas as pd
from math import erf, sqrt, log
from scipy.stats import norm
df = pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "games.csv")
df = df[df.home_score.notna() & df.spread_line.notna()].copy()
df["margin"] = df.home_score-df.away_score
# nflverse spread_line: positive = home favoured by that many
df["resid"] = df.margin-df.spread_line
reg = df[df.game_type=="REG"].copy()
print("games",len(reg),"seasons",reg.season.min(),reg.season.max())
# G1 spread bias and SD
for lo,hi in [(1999,2009),(2010,2019),(2020,2022),(2023,2030)]:
    r=reg[(reg.season>=lo)&(reg.season<=hi)].resid
    print(f"G1 {lo}-{hi} n={len(r)} bias={r.mean():+.2f}+/-{r.std()/sqrt(len(r)):.2f} SD={r.std():.2f}")
for a,b in [(0,3),(3,7),(7,10),(10,40)]:
    r=reg[(reg.spread_line.abs()>a)&(reg.spread_line.abs()<=b)].resid
    print(f"  |spread| {a}-{b}: n={len(r)} SD={r.std():.2f}")
# G2 home margin by era
for lo,hi in [(2000,2009),(2010,2019),(2020,2022),(2023,2030)]:
    s=reg[(reg.season>=lo)&(reg.season<=hi)&(reg.location=="Home")]
    print(f"G2 {lo}-{hi} home margin {s.margin.mean():+.2f} spread-implied {s.spread_line.mean():+.2f} home win% {(s.margin>0).mean()*100:.1f} n={len(s)}")
# G3 rest
reg["rd"]=reg.home_rest-reg.away_rest
def grp(mask,name):
    s=reg[mask&(reg.location=="Home")]
    print(f"  {name}: n={len(s)} resid {s.resid.mean():+.2f}+/-{s.resid.std()/sqrt(max(len(s),1)):.2f} raw margin vs spread-free {s.margin.mean():+.2f}")
print("G3 rest (resid vs spread, home perspective)")
grp(reg.away_rest.le(6)&reg.home_rest.ge(7),"away short rest, home normal")
grp(reg.home_rest.le(6)&reg.away_rest.ge(7),"home short rest, away normal")
grp(reg.home_rest.ge(10)&reg.away_rest.le(8),"home off bye vs normal away")
grp(reg.away_rest.ge(10)&reg.home_rest.le(8),"away off bye vs normal home")
grp(reg.home_rest.ge(10)&reg.away_rest.ge(10),"both off bye")
# G4 key numbers
m=reg.margin.abs(); 
print("G4 margin frequency %:",{k:round((m==k).mean()*100,1) for k in [1,2,3,4,6,7,10,14]},"normal(SD13.5) expected 3:",round((norm.cdf(3.5/13.5)-norm.cdf(2.5/13.5))*200,1),"7:",round((norm.cdf(7.5/13.5)-norm.cdf(6.5/13.5))*200,1))
# G5 favorite win prob by spread vs normal(SD)
reg["fav_home"]=reg.spread_line>=0
reg["fav_win"]=np.where(reg.fav_home,reg.margin>0,reg.margin<0)
reg["fav_tie"]=reg.margin==0
rr=reg[(reg.spread_line.abs()>0)].copy()
print("G5 favourite win% by spread bucket (ties=half) vs normal SD13.5 / market ML implied")
def mlp(row):
    ml=row.home_moneyline if row.fav_home else row.away_moneyline
    mo=row.away_moneyline if row.fav_home else row.home_moneyline
    if pd.isna(ml) or pd.isna(mo): return np.nan
    f=lambda x: (-x/(-x+100)) if x<0 else (100/(x+100))
    a,b=f(ml),f(mo); return a/(a+b)
rr["mkt"]=rr.apply(mlp,axis=1)
rr["norm"]=norm.cdf((rr.spread_line.abs())/13.5)
rr["fw"]=rr.fav_win+0.5*rr.fav_tie
for a,b in [(0,3),(3,6),(6,9),(9,13),(13,40)]:
    s=rr[(rr.spread_line.abs()>a)&(rr.spread_line.abs()<=b)]
    print(f"  {a}-{b}: n={len(s)} hit {s.fw.mean()*100:.1f} normal {s.norm.mean()*100:.1f} mkt-ML {s.mkt.mean()*100:.1f}")
# out-of-time: train <=2022, test 2023+ ; models: market ML, spread-normal, Elo+rest logistic
t=rr[(rr.season>=2006)&rr.mkt.notna()].copy()
t["y"]=np.where(t.fav_home,t.margin>0,t.margin<0).astype(float)+0.5*(t.margin==0)
te=t[t.season>=2023]
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
def br(p,y): return (p-y)**2
for name,p in [("market ML",te.mkt.values),("spread normal13.5",te.norm.values)]:
    print(f"G6 test n={len(te)} {name}: logloss {ll(p,te.y.values).mean():.4f} brier {br(p,te.y.values).mean():.4f}")
print(" base rate 0.5-ish n/a; fav hit",te.y.mean())
# scale-fitted spread normal on train
tr=t[t.season<2023]
best=min(np.arange(11,16,0.25),key=lambda s: ll(norm.cdf(tr.spread_line.abs()/s),tr.y.values).mean())
p=norm.cdf(te.spread_line.abs()/best); print(f" fitted SD {best} -> test logloss {ll(p,te.y.values).mean():.4f}")
# bootstrap CI market vs spread-fit
d=ll(te.mkt.values,te.y.values)-ll(p,te.y.values); rng=np.random.default_rng(0)
bs=[rng.choice(d,len(d)).mean() for _ in range(2000)]; print(f" market minus spread-fit logloss {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}")
# G7 Elo (margin-based) + rest adds to market ML?  logistic on logit(mkt) + elo diff + rest diff, train<=2022 test 2023+
import math
elo={};hfa=0
rows=[]
for _,r in reg.sort_values(["season","week","gameday"]).iterrows():
    h,a=r.home_team,r.away_team
    for tm in (h,a):
        if tm not in elo: elo[tm]=1500
    rows.append((r.game_id,elo[h]-elo[a]))
    e=1/(1+10**(-(elo[h]-elo[a]+48)/400))
    res=1 if r.margin>0 else 0 if r.margin<0 else .5
    mov=math.log(abs(r.margin)+1)*2.2/((abs(elo[h]-elo[a]))*0.001+2.2) if r.margin!=0 else 1
    k=20*mov; elo[h]+=k*(res-e); elo[a]-=k*(res-e)
ed=dict(rows)
t["elo_d"]=t.game_id.map(ed)*np.where(t.fav_home,1,-1)/100
t["rest_d"]=((t.home_rest-t.away_rest).clip(-7,7))*np.where(t.fav_home,1,-1)/7
from sklearn.linear_model import LogisticRegression
lg=lambda x: np.log(x/(1-x))
def fit(cols):
    X=np.c_[lg(t[t.season<2023].mkt)] if not cols else np.c_[lg(t[t.season<2023].mkt),t[t.season<2023][cols].values]
    m=LogisticRegression(C=1e6,max_iter=1000).fit(X,(t[t.season<2023].y>0.5).astype(int))
    Xt=np.c_[lg(te.mkt)] if not cols else np.c_[lg(te.mkt),te[cols].values]
    return m.predict_proba(Xt)[:,1],m
te=t[t.season>=2023]
base,_=fit([]); e1,m1=fit(["elo_d"]); e2,m2=fit(["elo_d","rest_d"])
yb=(te.y>0.5).astype(float).values
for nm,pp,m in [("market(recalibrated)",base,None),("+Elo",e1,m1),("+Elo+rest",e2,m2)]:
    print(f"G7 {nm}: logloss {ll(pp,yb).mean():.4f}", "coefs",None if m is None else np.round(m.coef_,3))
for nm,pp in [("+Elo",e1),("+Elo+rest",e2)]:
    d=ll(base,yb)-ll(pp,yb); bs=[rng.choice(d,len(d)).mean() for _ in range(2000)]
    print(f"  gain of {nm} over market: {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}")
# G8 QB change / division / wind / total
reg["tot_resid"]=reg.home_score+reg.away_score-reg.total_line
print("G8 totals: overall resid",round(reg.tot_resid.mean(),2),"SD",round(reg.tot_resid.std(),2))
for nm,mk in [("wind>=15",reg.wind>=15),("dome",reg.roof.isin(["dome","closed"])),("temp<=32",reg.temp<=32)]:
    s=reg[mk&reg.total_line.notna()]; print(f"  {nm}: n={len(s)} total resid {s.tot_resid.mean():+.2f}+/-{s.tot_resid.std()/sqrt(len(s)):.2f} under% {(s.tot_resid<0).mean()*100:.1f}")
for nm,mk in [("div game",reg.div_game==1),("non-div",reg.div_game==0)]:
    s=reg[mk&(reg.location=="Home")]; fav=np.where(s.spread_line>=0,s.resid,-s.resid)
    print(f"  {nm}: favourite cover resid {fav.mean():+.2f}+/-{fav.std()/sqrt(len(s)):.2f} n={len(s)}")
reg=reg.sort_values(["season","week"])
print("G9 starting-QB change vs previous game")
last={}; chg=[]
for _,r in reg.iterrows():
    c=[]
    for side,q,t_ in (("h",r.home_qb_id,r.home_team),("a",r.away_qb_id,r.away_team)):
        c.append(1 if (t_ in last and last[t_]!=q and isinstance(q,str)) else 0)
        if isinstance(q,str): last[t_]=q
    chg.append(c)
reg["hchg"],reg["achg"]=zip(*chg)
for nm,mk in [("home QB changed",(reg.hchg==1)&(reg.achg==0)),("away QB changed",(reg.achg==1)&(reg.hchg==0))]:
    s=reg[mk&(reg.season>=2008)]; print(f"  {nm}: n={len(s)} resid vs spread {s.resid.mean():+.2f}+/-{s.resid.std()/sqrt(len(s)):.2f}")
