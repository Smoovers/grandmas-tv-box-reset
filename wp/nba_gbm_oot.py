"""NBA cycle 9: does the GBM (nba_wp recipe: spread feature) beat the plain probit out of time at game snapshots?
Train GBM on plays of seasons <=TRAIN_END (every 5th play), test on snapshot plays of later seasons. Usage: nba_gbm_oot.py <dir with p20XX.parquet>"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
D=sys.argv[1]
cols=["game_id","season_type","home_score","away_score","qtr","end_game_seconds_remaining","end_quarter_seconds_remaining","home_team_spread","game_spread_available","game_play_number"]
parts=[]
for y in range(2022,2028):
    try: d=pd.read_parquet(f"{D}/p{y}.parquet",columns=cols)
    except Exception as e: print("miss",y,e); continue
    d=d[d.season_type==2].dropna(subset=["home_score","away_score","qtr"]).sort_values(["game_id","game_play_number"])
    fin=d.groupby("game_id")[["home_score","away_score"]].last(); fin=fin[fin.home_score!=fin.away_score]
    d=d[d.game_id.isin(fin.index)].copy(); d["y"]=d.game_id.map((fin.home_score>fin.away_score).astype(int))
    ot=(d.qtr>4).astype(int); sec=np.where(ot==1,d.end_quarter_seconds_remaining,d.end_game_seconds_remaining); sec=np.clip(sec,0,None)
    sp=pd.to_numeric(d.home_team_spread,errors="coerce"); has=(d.game_spread_available.fillna(False).astype(bool)&sp.notna()).astype(int)
    X=pd.DataFrame({"sd":(d.home_score-d.away_score).values,"sec":sec,"ot":ot.values,"spread":np.where(has==1,sp.fillna(0),0),"has_sp":has.values,"qtr":d.qtr.clip(upper=5).values})
    X["sd_sqrt"]=X.sd/np.sqrt(X.sec+60); X["gid"]=d.game_id.values; X["y"]=d.y.values; X["sy"]=y; X["rem"]=d.end_game_seconds_remaining.values; X["q"]=d.qtr.values
    parts.append(X)
A=pd.concat(parts,ignore_index=True); print("plays",len(A),"games",A.gid.nunique())
# spread sign: positive spread = home favoured? check
g1=A[A.has_sp==1].groupby("gid").agg(sp=("spread","first"),fd=("sd","last")); sg=1 if np.corrcoef(g1.sp,g1.fd)[0,1]>0 else -1; print("spread sign",sg)
A["spread"]=A.spread  # model uses raw column like nba_wp (whatever sign convention it has)
F=["sd","sec","ot","spread","has_sp","qtr","sd_sqrt"]
def ll(p,y): p=np.clip(p,1e-5,1-1e-5); return -(y*np.log(p)+(1-y)*np.log(1-p))
mk=lambda: HistGradientBoostingClassifier(max_iter=300,learning_rate=0.07,max_leaf_nodes=48,min_samples_leaf=300,l2_regularization=1.0,random_state=0)
# snapshots
snaps=[2160,1440,720,360,180]; S=[]
for s in snaps:
    t=A[(A.rem>=s)&(A.q<=4)].groupby("gid").tail(1).copy(); t["snap"]=s; S.append(t)
S=pd.concat(S); S["exp"]=sg*S.spread; S["lead"]=S.sd; S["frac"]=S.rem/2880
S=S[(S.has_sp==1)&(S.rem>0)]
def fitgbm(end):
    tr=A[(A.sy<=end)&(A.sy>=2022)].iloc[::5]; m=mk().fit(tr[F],tr.y); return m
def probit(d,th): a,w,s,h=th; return norm.cdf((a*d.lead+w*d.exp*d.frac+h*d.frac)/(s*np.sqrt(d.frac)))
te=S[S.sy>=2026].copy(); trS=S[S.sy<=2025]
def nll(th,d): p=np.clip(probit(d,th),1e-5,1-1e-5); return -np.mean(d.y*np.log(p)+(1-d.y)*np.log(1-p))
r=minimize(lambda x:nll((1,1,x[0],0),trS),[14],method="Nelder-Mead"); te["p_rw"]=probit(te,(1,1,r.x[0],0)); print("RW sigma",r.x)
r2=minimize(lambda x:nll(tuple(x),trS),[1,1,14,0],method="Nelder-Mead"); te["p_fr"]=probit(te,tuple(r2.x)); print("free probit",np.round(r2.x,3))
m25=fitgbm(2025); te["p_g25"]=m25.predict_proba(te[F])[:,1]
m24=fitgbm(2024); te["p_g24"]=m24.predict_proba(te[F])[:,1]
def boot(a,b,g,n=300):
    df=pd.DataFrame({"g":g,"d":a-b}); gm=df.groupby("g").d.mean(); rng=np.random.default_rng(0); v=gm.values
    bs=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(n)]; return np.percentile(bs,2.5),np.percentile(bs,97.5)
print("\nOOT test games",te.gid.nunique())
for s in snaps:
    t=te[te.snap==s]; L={k:ll(t["p_"+k],t.y) for k in ["rw","fr","g25","g24"]}
    print(f"rem {s} n={len(t)}: ll rw {L['rw'].mean():.4f} free {L['fr'].mean():.4f} gbm25 {L['g25'].mean():.4f} gbm24 {L['g24'].mean():.4f}")
    for a,b,name in [("g25","rw","gbm25-rw"),("g25","fr","gbm25-free"),("g25","g24","gbm25-gbm24")]:
        lo,hi=boot(L[a].values,L[b].values,t.gid.values); print(f"    {name}: {L[a].mean()-L[b].mean():+.4f} CI {lo:+.4f}..{hi:+.4f}")
print("\nGBM25 calibration at snapshots (all snaps pooled):")
te["bk"]=pd.cut(te.p_g25,[0,.05,.1,.2,.35,.5,.65,.8,.9,.95,1])
print(te.groupby("bk",observed=True).agg(n=("y","size"),act=("y","mean"),pred=("p_g25","mean"),rw=("p_rw","mean")).round(3))
for s in [1440,360,180]:
    t=te[te.snap==s].copy(); t["bk"]=pd.cut(t.p_g25,[0,.1,.2,.35,.5,.65,.8,.9,1]); print("\nsnap",s); print(t.groupby("bk",observed=True).agg(n=("y","size"),act=("y","mean"),gbm=("p_g25","mean"),rw=("p_rw","mean")).round(3))
# lead-table check: GBM vs measured rate for up 10-14 at HT, up 5-9 @6min etc
print("\nlead table vs gbm (leader perspective, test only):")
te["al"]=te.lead.abs(); te["pl"]=np.where(te.lead>0,te.p_g25,1-te.p_g25); te["pr"]=np.where(te.lead>0,te.p_rw,1-te.p_rw); te["lw"]=np.where(te.lead>0,te.y,1-te.y)
for s,name in [(1440,"HT"),(720,"Q3"),(360,"6min"),(180,"3min")]:
    for lo,hi in [(1,4),(5,9),(10,14),(15,19),(20,99)]:
        h=te[(te.snap==s)&(te.al>=lo)&(te.al<=hi)]
        if len(h)>20: print(f" {name} lead {lo}-{hi}: n={len(h)} actual {h.lw.mean():.3f} gbm {h.pl.mean():.3f} rw {h.pr.mean():.3f}")
