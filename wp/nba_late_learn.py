"""NBA late game: lead hold by time, spread value late, fouling-pace, home-leader bump. Usage: nba_late_learn.py <dir with p20XX.parquet>
GUESSES written BEFORE running:
1. Leader win rate at 3:00 left: lead 3 ~70%, lead 5 ~78%, lead 10 ~93%, lead 15 ~99%.
2. At 1:00 left: lead 3 ~80%, lead 5 ~90%, lead 8 ~97%.
3. Pregame spread still matters at 3:00 left for close games (lead<=5): favourite-leader holds >=5 pts more than dog-leader.
4. Scoring pace (total pts/min) in the last 2 min of games within 6 pts is >=1.3x the pace in the 2nd-half minutes before (fouling, FTs).
5. Home leaders hold no better than away leaders (<=2 pts diff) at 3:00 left, lead<=8.
6. A normal random-walk model (sd = s*sqrt(min left), s fit on train) calibrates within 2 pts at 1:00 left for leads 1-10.
Train = through 2024-25, test = 2025-26 + 2026-27."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
D=sys.argv[1];rows=[];pace=[]
cols=["game_id","season","season_type","home_score","away_score","qtr","end_game_seconds_remaining","home_team_spread","game_spread_available","game_play_number"]
for y in range(2022,2028):
    d=pd.read_parquet(f"{D}/p{y}.parquet",columns=cols);d=d[d.season_type==2].dropna(subset=["home_score","away_score","qtr","end_game_seconds_remaining"]).sort_values(["game_id","game_play_number"])
    fin=d.groupby("game_id")[["home_score","away_score"]].last();fin=fin[fin.home_score!=fin.away_score]
    sp=d[d.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first()
    d=d[d.game_id.isin(fin.index)&(d.qtr<=4)]
    for rem in [300,180,120,60,30]:
        s=d[d.end_game_seconds_remaining>=rem].groupby("game_id").tail(1).copy();s["snap"]=rem;s["sy"]=y
        s["y"]=s.game_id.map((fin.home_score>fin.away_score).astype(int));s["spread"]=s.game_id.map(sp)
        rows.append(s[["game_id","sy","snap","home_score","away_score","y","spread"]])
    # pace: points scored between 720(rem)=Q4 start..120 vs last 120, for games close (|lead|<=6) at 120
    a=d[d.end_game_seconds_remaining>=120].groupby("game_id").tail(1).set_index("game_id");b=d[d.end_game_seconds_remaining>=720].groupby("game_id").tail(1).set_index("game_id")
    e=d.groupby("game_id").tail(1).set_index("game_id")
    c=pd.DataFrame({"t_a":a.home_score+a.away_score,"t_b":b.home_score+b.away_score,"t_e":e.home_score+e.away_score,"lead":(a.home_score-a.away_score).abs(),"sy":y}).dropna()
    pace.append(c)
S=pd.concat(rows);S["lead"]=S.home_score-S.away_score;S=S[S.lead!=0]
fm=S[S.snap==300].dropna(subset=["spread"]);sg=1 if np.corrcoef(fm.spread,fm.lead)[0,1]>0 else -1
S["exp"]=sg*S.spread;S["al"]=S.lead.abs();S["lw"]=np.where(S.lead>0,S.y,1-S.y);S["home_lead"]=(S.lead>0).astype(int)
S["fav_lead"]=np.where(S.lead>0,S.exp>0,S.exp<0).astype(float);S.loc[S.exp.isna(),"fav_lead"]=np.nan
S["test"]=(S.sy>=2026).astype(int)
def se(p,n):return (p*(1-p)/max(n,1))**.5
print("games",S.game_id.nunique())
print("\n== G1/G2 leader hold by lead (train / test)")
for snap in [300,180,60,30]:
    print(f"-- {snap//60}:{snap%60:02d} left")
    for lo,hi in [(1,1),(2,2),(3,3),(4,5),(6,7),(8,10),(11,15),(16,99)]:
        o=[]
        for t in [0,1]:
            g=S[(S.snap==snap)&(S.al>=lo)&(S.al<=hi)&(S.test==t)];o.append((g.lw.mean(),len(g)))
        print(f"  lead {lo}-{hi}: train {o[0][0]*100:5.1f}% (n={o[0][1]}) test {o[1][0]*100:5.1f}% (n={o[1][1]}) +/-{se(o[1][0],o[1][1])*100:.1f}")
print("\n== G3 fav-leader vs dog-leader at 3:00 (lead 1-5, 6-10), all seasons")
for lo,hi in [(1,5),(6,10)]:
    for snap in [180]:
        g=S[(S.snap==snap)&(S.al>=lo)&(S.al<=hi)&S.fav_lead.notna()]
        for f in [1,0]:
            h=g[g.fav_lead==f];print(f"  lead {lo}-{hi} {'fav' if f else 'dog'} leads: {h.lw.mean()*100:5.1f}% n={len(h)} +/-{se(h.lw.mean(),len(h))*100:.1f}")
        # logistic with al, fav_lead
        import statsmodels.api as sm
        X=sm.add_constant(np.c_[g.al,g.fav_lead]);m=sm.Logit(g.lw,X).fit(disp=0);print("   logit coefs al, fav_lead:",m.params.iloc[1:].round(3).values,"se",m.bse.iloc[1:].round(3).values)
print("\n== G4 pace")
P=pd.concat(pace);P=P[P.lead<=6]
last2=(P.t_e-P.t_a)/2;before=(P.t_a-P.t_b)/10  # pts/min in last 2 min vs min 10..2 left
print(f"  n={len(P)} close games: pts/min last 2 = {last2.mean():.2f}, previous 10 min = {before.mean():.2f}, ratio {last2.mean()/before.mean():.2f}")
Q=pd.concat(pace);Q=Q[Q.lead>=15];print(f"  blowouts (>=15 at 2:00) n={len(Q)}: last2 {((Q.t_e-Q.t_a)/2).mean():.2f} vs prev {((Q.t_a-Q.t_b)/10).mean():.2f}")
print("\n== G5 home vs away leader at 3:00 (lead 1-8)")
for t in [0,1]:
    g=S[(S.snap==180)&(S.al<=8)&(S.test==t)]
    h=g[g.home_lead==1];a=g[g.home_lead==0];
    # control for lead size via logistic
    import statsmodels.api as sm
    X=sm.add_constant(np.c_[g.al,g.home_lead]);m=sm.Logit(g.lw,X).fit(disp=0)
    print(f"  {'test' if t else 'train'}: home leaders {h.lw.mean()*100:.1f}% (n={len(h)}) away {a.lw.mean()*100:.1f}% (n={len(a)}); logit home coef {m.params.iloc[2]:.3f} +/- {m.bse.iloc[2]:.3f}")
print("\n== G6 random walk: s fit on train per snap, calibration on test")
for snap in [300,180,60,30]:
    tr=S[(S.snap==snap)&(S.test==0)&(S.al<=15)];te=S[(S.snap==snap)&(S.test==1)&(S.al<=15)]
    best=None
    for s in np.arange(1.5,6.01,0.05):
        p=norm.cdf(tr.al/(s*np.sqrt(snap/60)));ll=-np.mean(tr.lw*np.log(p.clip(1e-6,1-1e-6))+(1-tr.lw)*np.log((1-p).clip(1e-6,1)))
        if best is None or ll<best[0]:best=(ll,s)
    s=best[1];p=norm.cdf(te.al/(s*np.sqrt(snap/60)))
    ll=-np.mean(te.lw*np.log(p.clip(1e-6,1-1e-6))+(1-te.lw)*np.log((1-p).clip(1e-6,1)))
    print(f"-- {snap//60}:{snap%60:02d} s={s:.2f} pts/sqrt(min); test ll {ll:.4f}")
    for lo,hi in [(1,3),(4,6),(7,10),(11,15)]:
        m=(te.al>=lo)&(te.al<=hi);print(f"   lead {lo}-{hi}: pred {p[m].mean()*100:5.1f}% actual {te.lw[m].mean()*100:5.1f}% n={m.sum()}")
print("\n== G7 OOT: random-walk (al/sqrt(min)) vs + leader-signed pregame spread, lead<=12, bootstrap CI of ll gain on test")
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(0)
for snap in [300,180,60]:
    g=S[(S.snap==snap)&(S.al<=12)&S.exp.notna()].copy();g["z"]=g.al/np.sqrt(snap/60);g["sx"]=np.where(g.lead>0,g.exp,-g.exp)/np.sqrt(snap/60+1)
    tr=g[g.test==0];te=g[g.test==1]
    def fit(cols):return LogisticRegression(C=1e4).fit(tr[cols],tr.lw)
    a=fit(["z"]);b=fit(["z","sx"])
    def ll(m,c):
        p=m.predict_proba(te[c])[:,1].clip(1e-6,1-1e-6);return -(te.lw*np.log(p)+(1-te.lw)*np.log(1-p)).values
    la=ll(a,["z"]);lb=ll(b,["z","sx"]);d=la-lb
    bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(f"-- {snap//60}:{snap%60:02d} n_test={len(te)} ll rw {la.mean():.4f} +spread {lb.mean():.4f} gain {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}  coef sx {b.coef_[0][1]:.3f}")
