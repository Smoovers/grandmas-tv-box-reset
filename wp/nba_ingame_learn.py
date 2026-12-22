"""NBA in-game learn: lead vs time win rates, random-walk model calibration, spread value late. Usage: nba_ingame_learn.py <dir with p20XX.parquet>"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
D=sys.argv[1]; rows=[]
cols=["game_id","season","season_type","home_score","away_score","qtr","end_game_seconds_remaining","home_team_spread","game_spread_available","game_play_number"]
for y in range(2022,2028):
    d=pd.read_parquet(f"{D}/p{y}.parquet",columns=cols); d=d[d.season_type==2].dropna(subset=["home_score","away_score","qtr"]).sort_values(["game_id","game_play_number"])
    fin=d.groupby("game_id")[["home_score","away_score"]].last(); fin=fin[fin.home_score!=fin.away_score]
    sp=d[d.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first()
    d=d[d.game_id.isin(fin.index)&(d.end_game_seconds_remaining.notna())]
    for rem in [1800,1440,1080,720,360,180]:   # sec remaining: half-ish snapshots
        s=d[d.end_game_seconds_remaining>=rem].groupby("game_id").tail(1) if False else None
    d=d.assign(rem=d.end_game_seconds_remaining)
    for rem in [2160,1440,720,360,180]:   # end Q1(2160),HT(1440),end Q3(720),6min left,3min left
        s=d[(d.rem>=rem)&(d.qtr<=4)].groupby("game_id").tail(1).copy(); s["snap"]=rem; s["season_y"]=y
        s["y"]=s.game_id.map((fin.home_score>fin.away_score).astype(int)); s["spread"]=s.game_id.map(sp)
        rows.append(s[["game_id","season_y","snap","home_score","away_score","rem","y","spread"]])
S=pd.concat(rows); S["lead"]=S.home_score-S.away_score
# sign check of spread: positive = home favoured?
fin_m=S[S.snap==2160]; print("games",S.game_id.nunique(),"corr spread vs final-lead proxy",np.corrcoef(fin_m.dropna(subset=['spread']).spread,fin_m.dropna(subset=['spread']).lead)[0,1])
sg=1 if np.corrcoef(fin_m.dropna(subset=['spread']).spread,fin_m.dropna(subset=['spread']).lead)[0,1]>0 else -1
S["exp"]=sg*S.spread; S["frac"]=S.rem/2880
# G1/G2/G4: leader win rate by lead bucket, using abs lead, leader = team ahead
S["al"]=S.lead.abs(); S["lw"]=np.where(S.lead>0,S.y,1-S.y)
for snap,name in [(1440,"HT"),(720,"end Q3"),(360,"6 min left"),(180,"3 min left")]:
    g=S[S.snap==snap]; print("\n",name)
    for lo,hi in [(1,4),(5,9),(10,14),(15,19),(20,29),(30,99)]:
        h=g[(g.al>=lo)&(g.al<=hi)]
        if len(h): print(f"  lead {lo}-{hi}: n={len(h):5d} leader wins {h.lw.mean()*100:5.1f}% +/- {100*np.sqrt(h.lw.mean()*(1-h.lw.mean())/len(h)):.1f}")
# G3: random walk model: remaining diff ~ N(exp*frac, sig^2*frac) ; fit sig on train
M=S.dropna(subset=["exp"]).copy(); M=M[M.rem>0]
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
tr=M[M.season_y<=2025]; te=M[M.season_y>=2026]
best=None
for sig in np.arange(10,17.01,.5):
    z=(tr.lead+tr.exp*tr.frac)/(sig*np.sqrt(tr.frac)); l=ll(norm.cdf(z),tr.y)
    if best is None or l<best[0]: best=(l,sig)
sig=best[1]; print("\nfitted sigma (train)",sig,"| guess 13.5")
def pm(d,s,w=1.0): return norm.cdf((d.lead+w*d.exp*d.frac)/(s*np.sqrt(d.frac)))
print("OOT by snap: n, logloss guess(13.5), fitted, no-spread(fitted), actual vs fitted-pred mean")
for snap in [2160,1440,720,360,180]:
    t=te[te.snap==snap]; 
    print(f" rem {snap}: n={len(t)} guess {ll(pm(t,13.5),t.y):.4f} fit {ll(pm(t,sig),t.y):.4f} nospread {ll(pm(t,sig,0),t.y):.4f} | act {t.y.mean():.3f} pred {pm(t,sig).mean():.3f}")
# bootstrap by game: spread value (nospread - with spread) at Q1/HT/Q3
rng=np.random.default_rng(0)
for snap in [2160,1440,720]:
    t=te[te.snap==snap].reset_index(drop=True); a=ll(pm(t,sig,0),t.y) ;
    d_=(-(t.y*np.log(np.clip(pm(t,sig,0),1e-4,1))+(1-t.y)*np.log(np.clip(1-pm(t,sig,0),1e-4,1))))-(-(t.y*np.log(np.clip(pm(t,sig),1e-4,1))+(1-t.y)*np.log(np.clip(1-pm(t,sig),1e-4,1))))
    bs=[d_.sample(len(d_),replace=True,random_state=int(i)).mean() for i in range(300)]
    print(f" spread value rem {snap}: {d_.mean():.4f} CI {np.percentile(bs,2.5):.4f}..{np.percentile(bs,97.5):.4f}")
# calibration of fitted RW on test, all snaps pooled, by pred bucket
te=te.assign(p=pm(te,sig)); te["pb"]=pd.cut(te.p,[0,.05,.1,.2,.35,.5,.65,.8,.9,.95,1])
print(te.groupby("pb",observed=True).agg(n=("y","size"),act=("y","mean"),pred=("p","mean")).round(3))
# spread-weight fit: does spread matter with weight 1?
for snap in [2160,1440,720]:
    t=tr[tr.snap==snap]; Xs=np.c_[t.lead/np.sqrt(t.frac),t.exp*np.sqrt(t.frac)]
    m=LogisticRegression(C=100,fit_intercept=False).fit(Xs,t.y); print(f" rem {snap} logistic coef lead/sqrtf {m.coef_[0][0]:.3f} spread*sqrtf {m.coef_[0][1]:.3f} (RW says ratio ~1 per unit sigma)")
