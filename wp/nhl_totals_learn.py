"""NHL cycle 22 learn-the-game: scoring / totals. Usage: nhl_totals_learn.py <dir with s2022..s2027.parquet>
Reg season only; walk-forward by month over 2025-26 + 2026-27 (team off/def rates + league means from earlier games only; >=8 GP each team).
GUESSES written BEFORE running (2026-12-22 cycle 22):
 1. Total goals are only slightly overdispersed: var/mean 1.05-1.25 (mean ~6.1).
 2. Team off/def rates (shrunk, additive) beat the league-mean total OOT by 0.5-1.5% RMSE, a small but real gain (CI excludes 0).
 3. A Poisson total built from that predicted mean is calibrated within 2 pts on P(total>=6) / P(>=7), and its log loss beats the league-mean baseline by <0.005.
 4. Home goals - away goals has fallen to about +0.10 per game in 2025-26+ (was ~+0.25 in 2022-23).
 5. Goals per game rose 2025-26 -> 2026-27 by >=0.1 (league scoring up).
 6. One-goal games (incl OT/SO) are ~38-42% of games, and independent Poisson from the model means predicts that within 2 pts.
 7. The second night of a back-to-back team scores fewer than rested teams by ~0.1-0.2 goals (weak).
"""
import sys, numpy as np, pandas as pd
from scipy.stats import poisson
D = sys.argv[1]
S = pd.concat([pd.read_parquet(f"{D}/s{y}.parquet", columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in range(2022,2028)])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
S["date"] = pd.to_datetime(S.game_date); S = S.sort_values(["date","game_id"]).reset_index(drop=True)
S["tot"] = S.home_score + S.away_score; S["m"] = S.home_score - S.away_score
print("games", len(S))
print("[1] var/mean by season"); print(S.groupby("season").tot.agg(["mean","var","count"]).assign(ratio=lambda d: d["var"]/d["mean"]).round(3))
print("[4] home-away goals by season"); print(S.groupby("season").apply(lambda g: pd.Series(dict(home=g.home_score.mean(), away=g.away_score.mean(), diff=(g.home_score-g.away_score).mean(), se=(g.home_score-g.away_score).std()/np.sqrt(len(g))))).round(3))
print("[5] goals/game by season"); print(S.groupby("season").tot.mean().round(3).to_dict())
print("[6] share of 1-goal games by season", S.groupby("season").apply(lambda g: (g.m.abs()==1).mean()).round(3).to_dict())
# team rates, within season, K shrink, prior-season carry 0.7 on off/def deviations
K=10; PRI=0.7
gf={}; ga={}; gp={}; prev={}; seas=None; hist={}; rows=[]
for r in S.itertuples():
    if r.season != seas:
        prev = {t:(gf[t]/gp[t], ga[t]/gp[t]) for t in gp if gp[t]>=20}; gf={}; ga={}; gp={}; seas=r.season
    h,a = r.home_team_abbr, r.away_team_abbr
    def rate(t):
        p = prev.get(t, (None,None)); n = gp.get(t,0)
        return gf.get(t,0)/max(n,1) if n else None
    # league mean per team-game from games so far this season (fallback 3.05)
    L = (sum(gf.values())/max(sum(gp.values()),1)) if sum(gp.values())>200 else 3.05
    def off(t):
        n=gp.get(t,0); p=prev.get(t,(L,L))[0]
        return ((gf.get(t,0)+K*(L+PRI*(p-L)))/(n+K)) - L
    def dfn(t):
        n=gp.get(t,0); p=prev.get(t,(L,L))[1]
        return ((ga.get(t,0)+K*(L+PRI*(p-L)))/(n+K)) - L
    b2b = lambda t: int(bool(hist.get(t)) and (r.date-hist[t]).days==1)
    rows.append(dict(season=r.season,date=r.date,gh=min(gp.get(h,0),gp.get(a,0)),th=r.home_score,ta=r.away_score,tot=r.tot,m=r.m,
        oh=off(h),da=dfn(a),oa=off(a),dh=dfn(h),b2bh=b2b(h),b2ba=b2b(a)))
    for t,f,g in ((h,r.home_score,r.away_score),(a,r.away_score,r.home_score)):
        gf[t]=gf.get(t,0)+f; ga[t]=ga.get(t,0)+g; gp[t]=gp.get(t,0)+1; hist[t]=r.date
X = pd.DataFrame(rows); X = X[X.gh>=8].reset_index(drop=True)
te = X[X.season>=2026].copy(); te["ym"]=te.date.dt.to_period("M")
mu_h=[];mu_a=[];base_t=[]
for ym,g in te.groupby("ym"):
    tr = X[(X.date<g.date.min()) & (X.season>=2024)].tail(1300)   # trailing ~1 season of earlier games
    Hm, Am = tr.th.mean(), tr.ta.mean()
    for i,r in g.iterrows():
        mu_h.append((i, Hm + r.oh + r.da)); mu_a.append((i, Am + r.oa + r.dh)); base_t.append((i, Hm+Am))
te["mh"]=pd.Series(dict(mu_h)); te["ma"]=pd.Series(dict(mu_a)); te["bt"]=pd.Series(dict(base_t))
te["pt"]=te.mh+te.ma; n=len(te); print("\ntest games", n)
def ci(d, B=3000):
    rng=np.random.default_rng(1); b=[rng.choice(d,len(d)).mean() for _ in range(B)]; return np.percentile(b,2.5),np.percentile(b,97.5)
se_m=(te.tot-te.pt)**2; se_b=(te.tot-te.bt)**2
print(f"[2] RMSE model {np.sqrt(se_m.mean()):.4f} baseline {np.sqrt(se_b.mean()):.4f}  gain {100*(1-np.sqrt(se_m.mean()/se_b.mean())):.2f}%  sq-err diff CI {ci((se_b-se_m).values)}")
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
for line in (5.5,6.5):
    k=int(line-0.5)  # over means tot>=k+1
    y=(te.tot>line).astype(int).values
    pm=1-poisson.cdf(k,te.pt.values); pb=1-poisson.cdf(k,te.bt.values)
    lm,lb=ll(pm,y),ll(pb,y); d=lb-lm
    print(f"[3] over {line}: ll model {lm.mean():.4f} base {lb.mean():.4f} gain {d.mean():+.4f} CI {tuple(round(x,4) for x in ci(d))}; pred {pm.mean():.3f} actual {y.mean():.3f}")
    q=pd.qcut(pm,4,duplicates="drop"); print("    by quartile pred/actual:", pd.DataFrame(dict(p=pm,y=y)).groupby(q,observed=True).mean().round(3).values.tolist())
# one-goal games: independent poisson
from scipy.stats import skellam
p1=(skellam.pmf(1,te.mh,te.ma)+skellam.pmf(-1,te.mh,te.ma)); print(f"[6] 1-goal game share test actual {(te.m.abs()==1).mean():.3f} poisson-pred {p1.mean():.3f}  (ties in reg time are not observable here; OT/SO inflate margin 1)")
print("    margin dist actual vs pred (|m|=1,2,3,4+):",[round((te.m.abs()==k).mean(),3) for k in (1,2,3)],round((te.m.abs()>=4).mean(),3),"| pred",[round((skellam.pmf(k,te.mh,te.ma)+skellam.pmf(-k,te.mh,te.ma)).mean(),3) for k in (1,2,3)])
print("[4] test home-away goals", round(te.m.mean(),3), "+/-", round(te.m.std()/np.sqrt(n),3))
# [7] B2B effect on own goals, controlling for model mean
for nm,col,mu,gcol in (("home","b2bh","mh","th"),("away","b2ba","ma","ta")):
    res=te[gcol]-te[mu]; a=res[te[col]==1]; b=res[te[col]==0]
    print(f"[7] {nm} B2B residual goals {a.mean():+.3f} (n={len(a)}, se {a.std()/np.sqrt(len(a)):.3f}) vs rested {b.mean():+.3f}")
