"""NBA in-game: free-parameter probit P=Phi((a*lead + w*spread*frac)/(s*sqrt(frac))) fit on train (<=2024-25), test OOT 2025-26+. Reuses snapshot build from nba_ingame_learn (exec)."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
src=open("wp/nba_ingame_learn.py").read().split("# G3:")[0]
sys.argv=[sys.argv[0],sys.argv[1]]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(src)
M=S.dropna(subset=["exp"]).copy(); M=M[M.rem>0]
tr=M[M.season_y<=2025]; te=M[M.season_y>=2026].copy()
def prob(d,th): a,w,s,h=th; return norm.cdf((a*d.lead+w*d.exp*d.frac+h*d.frac)/(s*np.sqrt(d.frac)))
def nll(th,d): p=np.clip(prob(d,th),1e-5,1-1e-5); return -np.mean(d.y*np.log(p)+(1-d.y)*np.log(1-p))
for name,fix in [("RW(a=1,w=1,h=0) fit sigma",lambda x:(1,1,x[0],0)),("free a,w,s,h",lambda x:tuple(x))]:
    x0=[14] if "RW" in name else [1,1,14,0]
    r=minimize(lambda x:nll(fix(x),tr),x0,method="Nelder-Mead"); th=fix(r.x)
    te["p_"+name[:2]]=prob(te,th); print(name,"params",np.round(th,3),"train ll %.4f"%r.fun)
y=te.y
def l(p): p=np.clip(p,1e-5,1-1e-5); return -(y*np.log(p)+(1-y)*np.log(1-p))
a,b=l(te.p_RW),l(te.p_fr)
for snap in [2160,1440,720,360,180]:
    m=(te.snap==snap).values; g=te.game_id.values[m]; d=(a-b).values[m]
    df=pd.DataFrame({"g":g,"d":d}); bs=[df.sample(len(df),replace=True,random_state=i).d.mean() for i in range(300)]
    print(f"rem {snap}: RW {a[m].mean():.4f} free {b[m].mean():.4f} gain {d.mean():.4f} CI {np.percentile(bs,2.5):.4f}..{np.percentile(bs,97.5):.4f}")
te["bk"]=pd.cut(te.p_fr,[0,.05,.1,.2,.35,.5,.65,.8,.9,.95,1])
print(te.groupby("bk",observed=True).agg(n=("y","size"),act=("y","mean"),pred=("p_fr","mean")).round(3))
