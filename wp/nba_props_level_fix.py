"""Cycle 48: does a logit-shift fix of the (conservative) NBA prop model beat it? 12-23 snapshot, Kalshi-settled.
Guesses (written before running): G1 a single logit shift fit on half the games fixes the under-estimate and beats the raw model on the other half (ll gain >0.005).
G2 even fixed, it still loses to Kalshi mid (ll worse by >0.005). G3 shift is not stable across the two halves (differ >0.1 logit).
Same-night split by game id (NOT out of time) -> indicative only; real test needs a second night.
python3 -I wp/nba_props_level_fix.py"""
import json, numpy as np, pandas as pd
S=pd.DataFrame(json.load(open("data/nba_props_snapshot_20261223.json")))
M={}
for f in ("nba_settle","nba_settle2"): M.update(json.load(open(f"data/{f}.json"))["m"])
S["res"]=S.ticker.map(lambda t:M.get(t,{}).get("result"))
G=S[S.res.isin(["yes","no"])].copy(); G["y"]=(G.res=="yes").astype(float); G["game"]=G.ticker.str.split("-").str[1]
lg=lambda p:np.log(np.clip(p,.01,.99)/(1-np.clip(p,.01,.99))); sg=lambda z:1/(1+np.exp(-z))
ll=lambda p,y:-(y*np.log(np.clip(p,.01,.99))+(1-y)*np.log(1-np.clip(p,.01,.99)))
def fit(d):
    best=None
    for a in np.arange(-.5,1.0,.01):
        l=ll(sg(lg(d.p_yes)+a),d.y).mean()
        if best is None or l<best[0]: best=(l,a)
    return best[1]
gs=sorted(G.game.unique()); rng=np.random.default_rng(3); res=[]
shifts=[]
for r in range(200):
    p=rng.permutation(gs); A=set(p[:len(gs)//2]); a=G[G.game.isin(A)]; b=G[~G.game.isin(A)]
    s=fit(a); shifts.append(s)
    res.append((ll(b.p_yes,b.y).mean()-ll(sg(lg(b.p_yes)+s),b.y).mean(), ll(sg(lg(b.p_yes)+s),b.y).mean()-ll(b.kmid,b.y).mean(), ll(b.p_yes,b.y).mean()-ll(b.kmid,b.y).mean()))
res=np.array(res)
print("games",len(gs),"props",len(G),"full-sample shift",round(fit(G),2))
print("shift across 200 random half splits: mean %.2f sd %.2f min %.2f max %.2f"%(np.mean(shifts),np.std(shifts),min(shifts),max(shifts)))
for n,c in zip(("gain of shifted model vs raw (holdout half)","shifted - kalshi ll","raw - kalshi ll"),res.T): print(n,"mean %+.4f  [%+.4f,%+.4f] over splits"%(c.mean(),np.percentile(c,2.5),np.percentile(c,97.5)))
