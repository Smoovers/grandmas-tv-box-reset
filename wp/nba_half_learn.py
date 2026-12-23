"""NOTE: home_team_spread is POSITIVE when home is favoured in this data (first run had the sign wrong in G3/G4; fixed before verdict).
NBA halftime / hot-shooting / runs learn. Usage: nba_half_learn.py <dir with p20XX.parquet>  (file year = season end year)
GUESSES written BEFORE running:
1. A team that shot >=50% from 3 (>=10 att) in the first half shoots within 2 pts of its OWN normal (leave-one-out season 3P%) in the second half: first-half 3P% has ~no carry-over (corr of H1 and H2 3P% (>=8 att each) < 0.05).
2. Halftime lead of 10-14 wins ~80% (75-85), 15-19 ~90%, 20+ ~96%.
3. After a 10-0 (or bigger) run, the run team's net margin over the next 4 game-minutes is within +-0.7 pts of what the pregame spread predicts (no momentum, no snap-back).
4. Second-half margin vs halftime lead, controlling for the spread: leaders ease off, coefficient on H1 lead in [-0.15,-0.02] (small mean reversion).
5. Adding the pregame spread to halftime lead improves OOT log loss >=0.005 (train 2023-2025, test 2026+2027).
Games = regular season only, ties dropped."""
import sys,numpy as np,pandas as pd,statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
D=sys.argv[1];rng=np.random.default_rng(0)
cols=["game_id","season_type","home_score","away_score","qtr","end_game_seconds_remaining","game_play_number","team_id","home_team_id","away_team_id","home_team_spread","game_spread_available","scoring_play","score_value","shooting_play","is_field_goal","text"]
HT=[];TH=[];RUNS=[]
for y in range(2023,2028):
    d=pd.read_parquet(f"{D}/p{y}.parquet",columns=cols);d=d[d.season_type==2].dropna(subset=["home_score","away_score","qtr","end_game_seconds_remaining"]).sort_values(["game_id","game_play_number"])
    fin=d.groupby("game_id")[["home_score","away_score"]].last();fin=fin[fin.home_score!=fin.away_score]
    sp=d[d.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first()
    d=d[d.game_id.isin(fin.index)&d.game_id.isin(sp.index)].copy()
    d["el"]=2880-d.end_game_seconds_remaining
    h=d[(d.qtr<=2)].groupby("game_id").tail(1).set_index("game_id")
    h=h[(h.qtr==2)&(h.end_game_seconds_remaining<=1440+60)]
    t=pd.DataFrame({"lead":h.home_score-h.away_score,"spread":sp.reindex(h.index)})
    t["hw"]=(fin.home_score>fin.away_score).reindex(t.index).astype(int);t["h2"]=(fin.home_score-fin.away_score).reindex(t.index)-t.lead;t["sy"]=y
    HT.append(t.reset_index())
    # threes by half
    s=d[(d.is_field_goal==True)&d.text.str.contains("three point",na=False)&d.team_id.notna()].copy()
    s["half"]=np.where(s.qtr<=2,1,np.where(s.qtr<=4,2,0));s=s[s.half>0];s["m"]=s.scoring_play.astype(int)
    g=s.groupby(["game_id","team_id","half"]).m.agg(["size","sum"]).unstack("half").fillna(0);g.columns=["a1","a2","m1","m2"];g=g.reset_index();g["sy"]=y;TH.append(g)
    # runs
    for gid,gg in d.groupby("game_id"):
        sc=gg[["home_score","away_score","el","qtr"]].to_numpy(float);hs=sc[:,0];as_=sc[:,1];el=sc[:,2]
        dh=np.diff(hs,prepend=0);da=np.diff(as_,prepend=0);rt=0;rp=0;fired=False;spv=sp[gid]
        idx=np.where((dh>0)|(da>0))[0];cur=0;pts=0
        for i in idx:
            side=1 if dh[i]>0 else -1
            if dh[i]>0 and da[i]>0:cur=0;pts=0;continue
            if side!=cur:cur=side;pts=0;fired=False
            pts+=dh[i] if side==1 else da[i]
            if pts>=10 and not fired and el[i]>=240 and el[i]<=2880-300:
                fired=True;j=np.searchsorted(el,el[i]+240,side="left")
                if j<len(el) and el[j]<=el[i]+330:
                    m=(hs[j]-as_[j])-(hs[i]-as_[i]);exp=spv/12
                    RUNS.append((gid,y,side*m,side*exp,side*(hs[i]-as_[i])))
HT=pd.concat(HT);TH=pd.concat(TH)
print("games with halftime row",len(HT))
# G1
print("\n== G1 hot 3P first half")
TH["p1"]=TH.m1/TH.a1.replace(0,np.nan);TH["p2"]=TH.m2/TH.a2.replace(0,np.nan)
b=TH[(TH.a1>=8)&(TH.a2>=8)];print(f"  corr H1 vs H2 3P% (>=8 att each): {np.corrcoef(b.p1,b.p2)[0,1]:.3f} n={len(b)}")
TH["key"]=TH.sy.astype(str)+"_"+TH.team_id.astype(str)
tot=TH.groupby("key")[["a1","a2","m1","m2"]].transform("sum");TH["loo"]=((tot.m1+tot.m2)-(TH.m1+TH.m2))/((tot.a1+tot.a2)-(TH.a1+TH.a2)).replace(0,np.nan)
hot=TH[(TH.a1>=10)&(TH.p1>=.5)&(TH.a2>=3)];cold=TH[(TH.a1>=10)&(TH.p1<=.2)&(TH.a2>=3)]
for nm,x in [("hot (>=50%)",hot),("cold (<=20%)",cold)]:
    w=x.a2;h2=x.m2.sum()/x.a2.sum();nrm=(x.loo*x.a2).sum()/x.a2.sum();h1=x.m1.sum()/x.a1.sum()
    print(f"  {nm}: n={len(x)} H1 3P% {h1*100:.1f}  H2 3P% {h2*100:.1f}  own normal (LOO) {nrm*100:.1f}  H2-minus-normal {100*(h2-nrm):+.1f} (+/-{100*(h2*(1-h2)/x.a2.sum())**.5:.1f})")
# G2
print("\n== G2 halftime lead -> win")
HT["al"]=HT.lead.abs();HT["lw"]=np.where(HT.lead>0,HT.hw,1-HT.hw)
for lo,hi in [(1,4),(5,9),(10,14),(15,19),(20,40)]:
    x=HT[(HT.al>=lo)&(HT.al<=hi)];p=x.lw.mean();print(f"  lead {lo}-{hi}: leader wins {p*100:.1f}% n={len(x)} +/-{100*(p*(1-p)/len(x))**.5:.1f}")
# G3
print("\n== G3 after 10-0 run")
R=pd.DataFrame(RUNS,columns=["gid","sy","m","exp","mar"]);R["d"]=R.m-R.exp
print(f"  runs n={len(R)} games={R.gid.nunique()}  next-4-min net margin {R.m.mean():+.2f}, spread-expected {R.exp.mean():+.2f}, diff {R.d.mean():+.2f}")
ids=R.gid.unique();grp={k:v.d.values for k,v in R.groupby("gid")};bs=[]
for _ in range(2000):
    pick=rng.choice(ids,len(ids));a=np.concatenate([grp[k] for k in pick]);bs.append(a.mean())
print(f"  game-clustered CI diff {np.percentile(bs,2.5):+.2f}..{np.percentile(bs,97.5):+.2f}")
for nm,x in [("run team ahead >=10 after run",R[R.mar>=10]),("within 9 either way",R[R.mar.abs()<10]),("run team still behind >=10",R[R.mar<=-10])]:
    print(f"   {nm}: n={len(x)} diff {x.d.mean():+.2f} (se {x.d.std()/len(x)**.5:.2f})")
print("   by season:",{int(k):round(v,2) for k,v in R.groupby("sy").d.mean().items()})
# G4
print("\n== G4 H2 margin ~ H1 lead + spread")
X=sm.add_constant(np.c_[HT.lead,HT.spread/2]);m=sm.OLS(HT.h2,X).fit();print("  coef lead, spread-half:",m.params[1:].round(3),"se",m.bse[1:].round(3))
# G5
print("\n== G5 OOT log loss")
tr=HT[HT.sy<=2025];te=HT[HT.sy>=2026]
def fit(cols):
    f=lambda d:np.c_[[d[c] for c in cols]].T
    lr=LogisticRegression(C=1e6).fit(f(tr),tr.hw);return lr.predict_proba(f(te))[:,1]
HT["xs"]=HT.spread;tr=HT[HT.sy<=2025];te=HT[HT.sy>=2026]
pa=fit(["lead"]);pb=fit(["lead","xs"]);la=-(te.hw*np.log(pa)+(1-te.hw)*np.log(1-pa)).values;lb=-(te.hw*np.log(pb)+(1-te.hw)*np.log(1-pb)).values
d=la-lb;bs=[rng.choice(d,len(d)).mean() for _ in range(3000)]
print(f"  n_test={len(te)} ll lead-only {la.mean():.4f}  lead+spread {lb.mean():.4f}  gain {d.mean():+.4f} (CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f})")
