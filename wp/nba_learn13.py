"""NBA cycle 47: does last game's result beat the closing spread next time? streaks, ATS persistence, season-end variance, home-dog/road-fav.
Usage: python3 -I wp/nba_learn13.py <dir with s20XX.parquet p20XX.parquet>
GUESSES written BEFORE running:
G1 A team's previous-game margin beyond the spread (cover margin) does NOT predict its next cover margin (slope |b|<0.05; market already prices it).
G2 Teams coming off a 20+ pt loss are NOT undervalued: next resid vs spread within +-1.0 pt.
G3 Season-to-date ATS record persists < r=.15 between 1st and 2nd half of a season (luck).
G4 Residual SD vs spread is >=0.7 pt larger in the last 10 days of the regular season (rest/tank) than Nov-Feb.
G5 Road favourites win at the spread-implied rate (within 2 pts), no home-dog bias.
G6 Win streaks (5+) do not beat the spread: resid within +-1.0.
Train = through 2024-25 (season<=2025), test = 2025-26 + 2026-27. Bootstrap over games."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
D=sys.argv[1];rng=np.random.default_rng(1)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","season","season_type","home_id","away_id","home_score","away_score","status_type_completed"]) for y in range(2022,2028)])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=pd.concat([pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"]).pipe(lambda p:p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first().reset_index()) for y in range(2022,2028)])
S=S.merge(sp,on="game_id");S["game_date"]=pd.to_datetime(S.game_date);S=S.sort_values(["game_date","game_id"]).reset_index(drop=True)
S["m"]=S.home_score-S.away_score
if np.corrcoef(S.m,S.home_team_spread)[0,1]<0:S["home_team_spread"]*=-1
S["exp"]=S.home_team_spread;S["res"]=S.m-S.exp
print("games",len(S),"resid mean %.2f sd %.2f"%(S.res.mean(),S.res.std()))
# team-game long table
H=S.assign(team=S.home_id,opp=S.away_id,home=1,tm=S.m,tres=S.res,texp=S.exp)
A=S.assign(team=S.away_id,opp=S.home_id,home=0,tm=-S.m,tres=-S.res,texp=-S.exp)
T=pd.concat([H,A]).sort_values(["team","game_date","game_id"]).reset_index(drop=True)
g=T.groupby(["team","season"])
T["p_res"]=g.tres.shift(1);T["p_m"]=g.tm.shift(1);T["n"]=g.cumcount()
T["streak"]=0
for (t,s),d in g:
    w=(d.tm>0).values;st=0;out=[]
    for x in w:
        out.append(st);st=(st+1 if st>0 else 1) if x else (st-1 if st<0 else -1)
    T.loc[d.index,"streak"]=out
T["season_ats_pre"]=g.tres.transform(lambda x:x.shift(1).expanding().mean())
tr=T[T.season<=2025];te=T[T.season>=2026]
def boot(d,f,B=400):
    ids=d.game_id.unique();gi={k:v for k,v in d.groupby("game_id").indices.items()}
    arr=d.reset_index(drop=True);vals=[]
    for _ in range(B):
        s=rng.choice(ids,len(ids));idx=np.concatenate([gi[i] for i in s]);vals.append(f(arr.iloc[idx]))
    return np.percentile(vals,[2.5,97.5])
def slope(d):
    d=d.dropna(subset=["p_res"]);return np.polyfit(d.p_res,d.tres,1)[0]
for nm,d in [("train",tr),("test",te)]:
    ci=boot(d.dropna(subset=["p_res"]),slope,200);print(f"G1 {nm}: slope of next cover margin on previous cover margin {slope(d):.3f} CI {ci.round(3)} n={d.p_res.notna().sum()}")
for nm,d in [("train",tr),("test",te)]:
    for lab,c in [("lost by 20+",d.p_m<=-20),("won by 20+",d.p_m>=20),("lost by 1-5",(d.p_m<0)&(d.p_m>=-5))]:
        x=d[c&d.p_m.notna()];ci=boot(x,lambda z:z.tres.mean(),200)
        print(f"G2 {nm} {lab}: n={len(x)} next resid {x.tres.mean():+.2f} CI {ci.round(2)}")
for nm,d in [("train",tr),("test",te)]:
    for lab,c in [("win streak 5+",d.streak>=5),("lose streak 5+",d.streak<=-5)]:
        x=d[c];ci=boot(x,lambda z:z.tres.mean(),200);print(f"G6 {nm} {lab}: n={len(x)} resid {x.tres.mean():+.2f} CI {ci.round(2)}")
# G3 ATS persistence: mean cover margin in first 40 games vs rest, per team-season
r=[]
for (t,s),d in g:
    if len(d)>=70:r.append((d.tres.iloc[:40].mean(),d.tres.iloc[40:].mean(),s))
r=np.array(r);print("G3 team-season n=%d corr 1H vs 2H cover margin %.3f"%(len(r),np.corrcoef(r[:,0],r[:,1])[0,1]),"by half-season boot CI",np.percentile([np.corrcoef(*r[rng.integers(0,len(r),len(r))][:,:2].T)[0,1] for _ in range(500)],[2.5,97.5]).round(2))
# G4 variance by calendar window
S["last10"]=False
for s,d in S.groupby("season"):
    S.loc[d.index,"last10"]=d.game_date>=d.game_date.max()-pd.Timedelta(days=10)
S["mon"]=S.game_date.dt.month
for nm,d in [("all",S)]:
    a=S[S.last10];b=S[S.mon.isin([11,12,1,2])]
    print(f"G4 resid sd last10d {a.res.std():.2f} (n={len(a)}) vs Nov-Feb {b.res.std():.2f} (n={len(b)}); mean resid last10 {a.res.mean():+.2f} se {a.res.std()/len(a)**.5:.2f}")
    sds=[(np.std(rng.choice(a.res.values,len(a)))-np.std(rng.choice(b.res.values,len(b)))) for _ in range(1000)];print("   sd diff CI",np.percentile(sds,[2.5,97.5]).round(2))
    for y in [2022,2023,2024,2025,2026]:
        aa=S[S.last10&(S.season==y)];print("   season",y,"last10 sd %.2f n=%d"%(aa.res.std(),len(aa)) if len(aa) else "")
# G5 road favourites / home dogs, normal cdf sd fitted on train
sd=S[S.season<=2025].res.std();S["pm"]=norm.cdf(S.exp/sd);S["y"]=(S.m>0).astype(int)
for nm,d in [("train",S[S.season<=2025]),("test",S[S.season>=2026])]:
    for lab,c in [("road fav (home spread<0)",d.exp<0),("home fav",d.exp>0)]:
        x=d[c];print(f"G5 {nm} {lab}: n={len(x)} home win {x.y.mean():.3f} implied {x.pm.mean():.3f} diff {x.y.mean()-x.pm.mean():+.3f} se {np.sqrt(x.y.mean()*(1-x.y.mean())/len(x)):.3f}")
