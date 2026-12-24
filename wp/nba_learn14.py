"""NBA cycle 52: is the closing spread equally accurate everywhere? error SD by spread size, favourite win-prob calibration, home-court drift, early season, weekday.
Usage: python3 -I wp/nba_learn14.py <dir with s20XX.parquet p20XX.parquet>
GUESSES written BEFORE running:
G1 Residual SD (margin - spread) is the same for small and big spreads (|spread|>=10 vs <3 within 0.7 pt).
G2 Favourites win at Phi(|spread|/13.5) within 2 pts in every spread bucket (no favourite-longshot bias).
G3 Mean resid (home court not fully priced) is within 0.5 pt of 0 every season, no drift.
G4 First 15 team-games of a season have SD >=0.7 larger than the rest (less info early).
G5 Games on Dec 24-27 (holiday slate) have mean resid within 1.5 pt of 0.
G6 Weekday/weekend: no day of week has mean resid beyond 1.5 pt.
Train = through 2024-25, test = 2025-26+2026-27. Bootstrap over games."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
D=sys.argv[1];rng=np.random.default_rng(1)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","season","season_type","home_id","away_id","home_score","away_score","status_type_completed"]) for y in range(2022,2028)])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=pd.concat([pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"]).pipe(lambda p:p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first().reset_index()) for y in range(2022,2028)])
S=S.merge(sp,on="game_id");S["game_date"]=pd.to_datetime(S.game_date);S=S.sort_values(["game_date","game_id"]).reset_index(drop=True)
S["m"]=S.home_score-S.away_score
if np.corrcoef(S.m,S.home_team_spread)[0,1]<0:S["home_team_spread"]*=-1
S["exp"]=S.home_team_spread;S["res"]=S.m-S.exp;S["ab"]=S.exp.abs()
H=S[["game_id","season","game_date","home_id"]].rename(columns={"home_id":"t"});A=S[["game_id","season","game_date","away_id"]].rename(columns={"away_id":"t"})
L=pd.concat([H,A]).sort_values(["t","game_date","game_id"]);L["k"]=L.groupby(["t","season"]).cumcount()
S=S.merge(L.groupby("game_id").k.min().rename("kmin"),on="game_id")
print("games",len(S),"mean resid %.2f sd %.2f"%(S.res.mean(),S.res.std()))
def bs(d,f,B=500):
    ids=d.game_id.values;v=[]
    n=len(d);a=d.reset_index(drop=True)
    for _ in range(B):v.append(f(a.iloc[rng.integers(0,n,n)]))
    return np.percentile(v,[2.5,97.5])
def show(name,d,f):
    est=f(d);ci=bs(d,f);print("  %-34s n=%5d %.3f [%.3f,%.3f]"%(name,len(d),est,*ci))
for lab,d in [("ALL",S),("TRAIN",S[S.season<=2025]),("TEST",S[S.season>=2026])]:
    print(lab)
    big=d[d.ab>=10];sm=d[d.ab<3];mid=d[(d.ab>=3)&(d.ab<10)]
    print(" G1 resid SD by |spread|")
    for nm,x in [("<3",sm),("3-10",mid),(">=10",big)]:show("SD "+nm,x,lambda z:z.res.std())
    print(" G2 fav win rate vs Phi(|s|/13.5)")
    for lo,hi in [(0,3),(3,6),(6,9),(9,12),(12,30)]:
        x=d[(d.ab>=lo)&(d.ab<hi)&(d.ab>0)];fw=((x.m*np.sign(x.exp))>0)
        x=x.assign(fw=fw.astype(float),pr=norm.cdf(x.ab/13.5));print("  fav %2d-%2d n=%4d win %.3f said %.3f diff %+.3f [%+.3f,%+.3f]"%(lo,hi,len(x),x.fw.mean(),x.pr.mean(),(x.fw-x.pr).mean(),*bs(x,lambda z:(z.fw-z.pr).mean())))
    print(" G3 mean resid by season")
    for s,x in d.groupby("season"):show("season %d"%s,x,lambda z:z.res.mean())
    print(" G4 early season (team-game idx<15) SD vs rest")
    e=d[d.kmin<15];r=d[d.kmin>=15]
    show("SD early",e,lambda z:z.res.std());show("SD rest",r,lambda z:z.res.std())
    print(" G5 Dec 24-27 mean resid");x=d[(d.game_date.dt.month==12)&(d.game_date.dt.day.between(24,27))];show("holiday",x,lambda z:z.res.mean())
    print(" G6 weekday mean resid")
    for w,x in d.groupby(d.game_date.dt.dayofweek):show("dow %d"%w,x,lambda z:z.res.mean())
