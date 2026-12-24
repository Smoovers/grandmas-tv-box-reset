"""NBA cycle 56: does the CLOSING spread price travel/schedule shape? team-specific home court, road trips, homestands, rematches, tip time.
Usage: python3 -I wp/nba_learn15.py <dir with s20XX.parquet p20XX.parquet>
GUESSES written BEFORE running:
G1 Team-specific home court (team's mean home resid, odd vs even home games) has split-half r < .15 (no team HCA beyond the priced one).
G2 Road team in 4th+ consecutive road game: mean resid within 1.0 pt of 0 (priced).
G3 Home team in 4th+ consecutive home game: mean resid within 1.0 pt of 0.
G4 Rematch within 14 days: previous game's resid has slope <.05 on this game's resid (no revenge/adjustment effect).
G5 Afternoon tips (start before 21:00 UTC) mean resid within 1.5 pt of 0.
G6 Denver home games (altitude) mean resid within 1.5 pt of 0 over the whole sample.
Train = through 2024-25, test = 2025-26+2026-27. Bootstrap over games."""
import sys,numpy as np,pandas as pd
D=sys.argv[1];rng=np.random.default_rng(1)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","game_date_time","season","season_type","home_id","away_id","home_abbreviation","home_score","away_score","status_type_completed"]) for y in range(2022,2028)])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=pd.concat([pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"]).pipe(lambda p:p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first().reset_index()) for y in range(2022,2028)])
S=S.merge(sp,on="game_id");S["dt"]=pd.to_datetime(S.game_date_time,utc=True);S=S.sort_values(["dt","game_id"]).reset_index(drop=True)
S["m"]=S.home_score-S.away_score
if np.corrcoef(S.m,S.home_team_spread)[0,1]<0:S["home_team_spread"]*=-1
S["res"]=S.m-S.home_team_spread
# consecutive home / away streak (within season)
L=pd.concat([S[["game_id","dt","season","home_id"]].rename(columns={"home_id":"t"}).assign(h=1),S[["game_id","dt","season","away_id"]].rename(columns={"away_id":"t"}).assign(h=0)]).sort_values(["t","dt"])
def streak(g):
    s=[];c=0;prev=None
    for h in g.h.values:
        c=c+1 if h==prev else 1;prev=h;s.append(c)
    return pd.Series(s,index=g.index)
L["st"]=L.groupby(["t","season"],group_keys=False).apply(streak)
H=L[L.h==1].set_index("game_id").st.rename("hst");A=L[L.h==0].set_index("game_id").st.rename("ast")
S=S.merge(H,on="game_id").merge(A,on="game_id")
# rematch: previous game between same pair within 14 days (res from the earlier game, in THIS game's home-team orientation)
S["pair"]=S.apply(lambda r:tuple(sorted([r.home_id,r.away_id])),axis=1)
prev=[];last={}
for r in S.itertuples():
    p=last.get(r.pair);v=np.nan
    if p and (r.dt-p[0]).days<=14 and p[3]==r.season:
        v=p[1] if p[2]==r.home_id else -p[1]
    prev.append(v);last[r.pair]=(r.dt,r.res,r.home_id,r.season)
S["prevres"]=prev
def bs(d,f,B=400):
    a=d.reset_index(drop=True);n=len(a);return np.percentile([f(a.iloc[rng.integers(0,n,n)]) for _ in range(B)],[2.5,97.5])
def show(nm,d,f):print("  %-36s n=%5d %.3f [%.3f,%.3f]"%(nm,len(d),f(d),*bs(d,f)))
for lab,d in [("ALL",S),("TRAIN",S[S.season<=2025]),("TEST",S[S.season>=2026])]:
    print(lab,"mean resid %.2f"%d.res.mean())
    print(" G2 road streak");
    for k in [1,2,3,4,5]:show("away streak %s"%(">=4" if k==4 else ("5+" if k==5 else k)) if k<4 else "away streak >=%d"%k,d[d.ast>=k] if k>=4 else d[d.ast==k],lambda z:z.res.mean())
    print(" G3 home streak")
    for k in [1,2,3,4]:show("home streak %d%s"%(k,"+" if k==4 else ""),d[d.hst>=k] if k==4 else d[d.hst==k],lambda z:z.res.mean())
    r=d.dropna(subset=["prevres"]);print(" G4 rematch<=14d slope of res on prev res")
    show("slope",r,lambda z:np.polyfit(z.prevres,z.res,1)[0])
    print(" G5 afternoon (<21 UTC)");show("early tip",d[d.dt.dt.hour<21],lambda z:z.res.mean());show("night",d[d.dt.dt.hour>=21],lambda z:z.res.mean())
    print(" G6 DEN home");show("DEN",d[d.home_abbreviation=="DEN"],lambda z:z.res.mean())
# G1 team HCA split-half
def hca_r(d):
    out=[]
    for _ in range(200):
        a=d.copy();a["half"]=rng.integers(0,2,len(a));g=a.groupby(["home_id","half"]).res.mean().unstack().dropna();out.append(np.corrcoef(g[0],g[1])[0,1])
    return np.array(out)
for lab,d in [("ALL",S),("TRAIN",S[S.season<=2025]),("TEST",S[S.season>=2026])]:
    o=hca_r(d);print("G1 team-home resid split-half r",lab,"%.3f sd %.3f"%(o.mean(),o.std()))
# per-team ranking (all): top/bottom
g=S.groupby("home_abbreviation").res.agg(["mean","count"]);g["se"]=S.groupby("home_abbreviation").res.std()/np.sqrt(g["count"]);print(g.sort_values("mean").iloc[[0,1,2,-3,-2,-1]].round(2))
