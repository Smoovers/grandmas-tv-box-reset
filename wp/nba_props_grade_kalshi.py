"""Grade the 12-23 NBA prop snapshot using Kalshi's own settlement (no box scores needed). Model vs plain last-10 vs Kalshi mid.
Guesses (written before running): G1 Kalshi mid beats my model on Brier (market has injury/minutes news). G2 model is too high on 'yes' for low lines (unders for teams w/ players out are not in model). G3 plain avg is worst. G4 Kalshi mid is calibrated by bucket within noise.
python3 -I wp/nba_props_grade_kalshi.py"""
import json, numpy as np, pandas as pd
S=pd.DataFrame(json.load(open("data/nba_props_snapshot_20261223.json")))
M={}
for f in ("nba_settle","nba_settle2"): M.update(json.load(open(f"data/{f}.json"))["m"])
S["res"]=S.ticker.map(lambda t:M.get(t,{}).get("result")); S["st"]=S.ticker.map(lambda t:M.get(t,{}).get("status"))
print("snapshot",len(S),"status",S.st.value_counts(dropna=False).to_dict())
G=S[S.res.isin(["yes","no"])].copy(); G["y"]=(G.res=="yes").astype(float); G["game"]=G.ticker.str.split("-").str[1]
print("graded",len(G),"games",G.game.nunique(),"hit",round(G.y.mean(),3),"mean said model",round(G.p_yes.mean(),3),"plain",round(G.plain_yes.mean(),3),"kalshi",round(G.kmid.mean(),3))
def ll(p,y): p=np.clip(p,.01,.99); return -(y*np.log(p)+(1-y)*np.log(1-p))
for c in ("p_yes","plain_yes","kmid"): G["l_"+c]=ll(G[c],G.y); G["b_"+c]=(G[c]-G.y)**2
gs=G.game.unique(); idx={g:np.where(G.game.values==g)[0] for g in gs}; rng=np.random.default_rng(1)
def boot(a,b):
    d=(G[a]-G[b]).values; out=[]
    for _ in range(2000):
        ii=np.concatenate([idx[g] for g in rng.choice(gs,len(gs))]); out.append(d[ii].mean())
    return d.mean(),np.percentile(out,2.5),np.percentile(out,97.5)
for c in ("p_yes","plain_yes","kmid"): print(c,"LL",round(G["l_"+c].mean(),4),"Brier",round(G["b_"+c].mean(),4))
for a,b,n in (("l_p_yes","l_kmid","LL model - kalshi"),("l_plain_yes","l_kmid","LL plain - kalshi"),("l_plain_yes","l_p_yes","LL plain - model"),("b_p_yes","b_kmid","Brier model-kalshi")):
    m,lo,hi=boot(a,b); print(n,f"{m:+.4f} [{lo:+.4f},{hi:+.4f}] (neg = first better)")
for lo,hi in ((0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,.9),(.9,1.01)):
    s=G[(G.kmid>=lo)&(G.kmid<hi)]
    if len(s): print(f"kmid {lo:.2f}-{hi:.2f} n={len(s):4d} hit {s.y.mean():.3f} kalshi {s.kmid.mean():.3f} model {s.p_yes.mean():.3f} plain {s.plain_yes.mean():.3f}")
for st,s in G.groupby("stat"): print(st,len(s),f"hit {s.y.mean():.3f} kalshi {s.kmid.mean():.3f} model {s.p_yes.mean():.3f} LL model {s.l_p_yes.mean():.4f} kalshi {s.l_kmid.mean():.4f}")
