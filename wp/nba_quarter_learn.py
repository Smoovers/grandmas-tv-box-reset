"""NBA quarters / overtime / tails / key numbers learn-the-game. Usage: nba_quarter_learn.py <dir with s20XX.parquet, p20XX.parquet>
GUESSES written BEFORE running:
1. Overtime happens in ~6% of reg-season games and is more common in close-spread games: ~7.5% at |spread|<3, ~3% at |spread|>=10. Normal(spread,13.5) tie-after-4Q rate matches within 1 pt.
2. Q4 is the lowest-scoring quarter (per team ~27.5 vs Q1 ~28.5), and Q1 is the highest.
3. Per-quarter margin SD is the same across Q1-Q4 within 10% (~6.5 pts), i.e. no quarter is special for variance.
4. |margin - spread| >= 20 occurs ~13% (normal SD 13.5 says 13.9%): tails are not fat in the NBA.
5. Heavy favorites (|spread|>=10) cover 49% (public overpays for favorites), small-sample noise-sized.
6. Final margins of exactly 3 are over-represented vs a smooth fit by >=10% (3-pt shots / late fouling) and margin 1-2 under-represented.
7. Winner of Q1 wins the game ~61%; winner of Q1 AND covers... (skip) -> instead: Q1 winner beats the spread-implied win prob by <1 pt (Q1 result adds nothing once you know the spread, at tipoff of Q2).
Train = through 2024-25, test = 2025-26 + 2026-27."""
import sys,re,numpy as np,pandas as pd
from scipy.stats import norm
D=sys.argv[1];Y=range(2022,2028)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","season","season_type","home_score","away_score","home_linescores","away_linescores","status_type_completed"]) for y in Y])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=[]
for y in Y:
    p=pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"])
    p=p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"])
    sp.append(p.groupby("game_id").home_team_spread.first().reset_index())
S=S.merge(pd.concat(sp),on="game_id")
def ls(s):return [float(x) for x in re.findall(r"'value': ([0-9.]+)",s)]
S["h"]=S.home_linescores.map(ls);S["a"]=S.away_linescores.map(ls)
S=S[(S.h.map(len)>=4)&(S.h.map(len)==S.a.map(len))].copy()
S["m"]=S.home_score-S.away_score
sg=1 if np.corrcoef(S.m,S.home_team_spread)[0,1]>0 else -1
S["exp"]=sg*S.home_team_spread;S["res"]=S.m-S.exp
S["ot"]=(S.h.map(len)>4).astype(int)
for i in range(4):
    S[f"qh{i}"]=S.h.map(lambda x:x[i]);S[f"qa{i}"]=S.a.map(lambda x:x[i])
S["rm"]=sum(S[f"qh{i}"]-S[f"qa{i}"] for i in range(4))
S["test"]=(S.season>=2026).astype(int)
SD=13.5
def ci(f,d,B=300,seed=0):
    r=np.random.default_rng(seed);ids=d.game_id.values;u=np.unique(ids);g=d.groupby("game_id");# game = row
    v=[f(d.iloc[r.integers(0,len(d),len(d))]) for _ in range(B)];return np.percentile(v,[2.5,97.5])
print("games",len(S),"train",(S.test==0).sum(),"test",S.test.sum())
# 1 OT
print("\n[1] OT rate");
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1])]:
    print(nm,f"all {d.ot.mean():.3f} (n={len(d)})")
    for lo,hi in [(0,3),(3,6),(6,10),(10,40)]:
        g=d[(d.exp.abs()>=lo)&(d.exp.abs()<hi)]
        pred=np.mean(norm.cdf((0.5-g.exp)/SD)-norm.cdf((-0.5-g.exp)/SD))  # P(reg margin==0) approx
        print(f"   |spread| {lo}-{hi}: OT {g.ot.mean():.3f} [{ci(lambda x:x.ot.mean(),g)[0]:.3f},{ci(lambda x:x.ot.mean(),g)[1]:.3f}] n={len(g)}  normal-tie {pred:.3f}")
# 1b home win in OT-bound games
o=S[S.ot==1];print(f"   home win | game went to OT: {(o.m>0).mean():.3f} n={len(o)}  (reg tie => coin flip?)")
# 2 quarter scoring
print("\n[2] mean points per team by quarter (all)")
for i in range(4):print(f"   Q{i+1}: {(S[f'qh{i}'].mean()+S[f'qa{i}'].mean())/2:.2f}")
t=S[S.test==1]
print("  test:",[round((t[f'qh{i}'].mean()+t[f'qa{i}'].mean())/2,2) for i in range(4)])
# 3 quarter margin SD
print("\n[3] per-quarter margin SD (home-away) after removing mean")
for i in range(4):
    q=S[f"qh{i}"]-S[f"qa{i}"];print(f"   Q{i+1}: mean {q.mean():.2f} SD {q.std():.2f}")
print(f"   Q4 SD when |lead after Q3|>=15: {(S[(S.qh0+S.qh1+S.qh2-S.qa0-S.qa1-S.qa2).abs()>=15].eval('qh3-qa3')).std():.2f}  <15: {(S[(S.qh0+S.qh1+S.qh2-S.qa0-S.qa1-S.qa2).abs()<15].eval('qh3-qa3')).std():.2f}")
# 4 tails
print("\n[4] |final margin - spread| tails (final incl OT)")
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1])]:
    r=d.res.abs();print(nm,"SD",round(d.res.std(),2),*[f">={k}: {np.mean(r>=k):.3f} (norm13.5 {2*(1-norm.cdf(k/13.5)):.3f}, norm at actual SD {2*(1-norm.cdf(k/d.res.std())):.3f})" for k in (10,15,20,25)])
# 5 ATS
print("\n[5] favorite covers")
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1]),("all",S)]:
    for lo,hi in [(0,5),(5,10),(10,40)]:
        g=d[(d.exp.abs()>=lo)&(d.exp.abs()<hi)&(d.res!=0)]
        fav=np.where(g.exp>0,g.res>0,g.res<0);fav=pd.Series(fav,index=g.index)
        # exclude spread push
        pv=fav.mean();print(f"  {nm} |spr| {lo}-{hi}: fav covers {pv:.3f} n={len(g)} se {np.sqrt(.25/len(g)):.3f}")
# 6 key numbers
print("\n[6] final margin (abs, incl OT) frequency vs smooth neighbors, all games")
am=S.m.abs().astype(int);vc=am.value_counts().sort_index()
for k in range(1,13):
    nb=np.mean([vc.get(k-2,np.nan),vc.get(k-1,np.nan),vc.get(k+1,np.nan),vc.get(k+2,np.nan)]) if k>2 else np.nan
    print(f"   {k}: {vc.get(k,0)} neighbor avg {nb:.0f}" if k>2 else f"   {k}: {vc.get(k,0)}")
# last-possession margin test: share of margins 1,2,3 of games
print(f"   share of games decided by 1-3: {np.mean(am<=3):.3f}; normal(spread,13.5) predicts {np.mean(norm.cdf((3.5-S.exp)/SD)-norm.cdf((0.5-S.exp)/SD)+norm.cdf((-0.5-S.exp)/SD)-norm.cdf((-3.5-S.exp)/SD)):.3f}")
# 7 Q1 winner
print("\n[7] Q1 result vs spread win prob")
S["pw"]=norm.cdf(S.exp/SD);S["hw"]=(S.m>0).astype(int);S["q1"]=S.qh0-S.qa0
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1])]:
    w=d[d.q1!=0];win=(w.q1>0)==(w.m>0);print(f"  {nm}: Q1 winner wins game {win.mean():.3f} n={len(w)}")
    for lo,hi in [(-99,-8),(-8,-3),(-3,3),(3,8),(8,99)]:
        g=d[(d.q1>=lo)&(d.q1<hi)];print(f"    Q1 margin {lo}..{hi}: home actual win {g.hw.mean():.3f} spread-implied {g.pw.mean():.3f} diff {g.hw.mean()-g.pw.mean():+.3f} n={len(g)} (se {np.sqrt(.25/len(g)):.3f}); margin resid mean {g.res.mean():+.2f}+-{g.res.std()/len(g)**.5:.2f}")
# 7b (added after seeing 7; guess 7 was badly posed because Q1 points are part of the final margin): how much of a Q1 lead survives?
print("\n[7b] rest-of-game margin (final-Q1) minus spread on Q1 margin: slope (negative = Q1 lead shrinks)")
S["rest"]=S.m-S.q1-S.exp
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1]),("all",S)]:
    X=np.c_[np.ones(len(d)),d.q1];b=np.linalg.lstsq(X,d.rest.values,rcond=None)[0];r=d.rest.values-X@b;se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*r.var(ddof=2))
    print(f"  {nm}: slope {b[1]:+.3f} +- {se[1]:.3f} (so a Q1 lead of 10 keeps {10*(1+b[1]):.1f} to the final)")
# 7c: fix confound (spread's own Q1 share): surprise = q1 - exp/4 ; rest surprise = (m-q1) - 0.75*exp
S["sq"]=S.q1-S.exp/4;S["sr"]=(S.m-S.q1)-0.75*S.exp
for nm,d in [("train",S[S.test==0]),("test",S[S.test==1])]:
    X=np.c_[np.ones(len(d)),d.sq];b=np.linalg.lstsq(X,d.sr.values,rcond=None)[0];r=d.sr.values-X@b;se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*r.var(ddof=2))
    print(f"[7c] {nm}: Q1 surprise -> rest-of-game surprise slope {b[1]:+.3f} +- {se[1]:.3f}")
