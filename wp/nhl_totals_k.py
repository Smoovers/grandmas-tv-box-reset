"""NHL cycle 22 follow-up: pick shrink K on 2023-24 + 2024-25 (walk-forward), then score the chosen K once on test (2025-26+2026-27). Usage: nhl_totals_k.py <dir>
Guess (before): heavier shrink (K~40-80) turns the rates from worse-than-mean into a roughly break-even; no K beats the league mean by >0.5% RMSE with a CI excluding 0."""
import sys, numpy as np, pandas as pd
D=sys.argv[1]
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in range(2022,2028)])
S=S[S.game_type=="R"].dropna(subset=["home_score"]).drop_duplicates("game_id"); S["date"]=pd.to_datetime(S.game_date); S=S.sort_values(["date","game_id"]).reset_index(drop=True)
def run(K,PRI=0.7):
    gf={};ga={};gp={};prev={};seas=None;rows=[];Hs=[];As=[]
    for r in S.itertuples():
        if r.season!=seas: prev={t:(gf[t]/gp[t],ga[t]/gp[t]) for t in gp if gp[t]>=20}; gf={};ga={};gp={};seas=r.season
        h,a=r.home_team_abbr,r.away_team_abbr
        L=(sum(gf.values())/max(sum(gp.values()),1)) if sum(gp.values())>200 else 3.1
        off=lambda t:((gf.get(t,0)+K*(L+PRI*(prev.get(t,(L,L))[0]-L)))/(gp.get(t,0)+K))-L
        dfn=lambda t:((ga.get(t,0)+K*(L+PRI*(prev.get(t,(L,L))[1]-L)))/(gp.get(t,0)+K))-L
        # baseline mean = trailing 1300 games' mean total (earlier games only)
        base=np.mean(Hs[-1300:])+np.mean(As[-1300:]) if len(Hs)>300 else 6.2
        adj=off(h)+dfn(a)+off(a)+dfn(h)
        rows.append((r.season,min(gp.get(h,0),gp.get(a,0)),r.home_score+r.away_score,base,base+adj))
        Hs.append(r.home_score);As.append(r.away_score)
        for t,f,g in ((h,r.home_score,r.away_score),(a,r.away_score,r.home_score)): gf[t]=gf.get(t,0)+f;ga[t]=ga.get(t,0)+g;gp[t]=gp.get(t,0)+1
    return pd.DataFrame(rows,columns=["season","gh","tot","base","pred"]).query("gh>=8")
def score(df,B=3000):
    d=(df.tot-df.base)**2-(df.tot-df.pred)**2; rng=np.random.default_rng(1); b=[rng.choice(d.values,len(d)).mean() for _ in range(B)]
    return 100*(1-np.sqrt(((df.tot-df.pred)**2).mean()/((df.tot-df.base)**2).mean())), np.percentile(b,2.5),np.percentile(b,97.5), df.tot.mean(), df.pred.mean(), df.base.mean()
res={K:run(K) for K in (10,30,60,100,200)}
print("K | train(2023,2024 seasons) RMSE gain% | test(2025,2026) gain% [CI of sq-err diff] | mean tot / pred / base on test")
for K,df in res.items():
    a=score(df[df.season.isin([2023,2024])]); t=score(df[df.season>=2025]); print(K, f"{a[0]:+.2f}", f"{t[0]:+.2f}", f"[{t[1]:+.3f},{t[2]:+.3f}]", round(t[3],3),round(t[4],3),round(t[5],3))
