"""NBA cycle 52 follow-up: does a spread-size-dependent sigma beat flat Phi(s/13.5) for win prob, out of time? (fit on train<=2025, score on 2026+; bootstrap over games)
Candidate fixed in advance: sigma(|s|)=a+b*|s| fit by max-likelihood on train home-win outcomes."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
sys.argv=[sys.argv[0],sys.argv[1]]
src=open(__file__.replace("nba_sigma_oot","nba_learn14")).read().split("print(\"games\"")[0]
exec(src)
S=S[S.exp!=0];S["y"]=(S.m>0).astype(float)
def p(par,d):
    a,b=par;sg=np.clip(a+b*d.ab.values,6,30);return np.clip(norm.cdf(d.exp.values/sg),1e-4,1-1e-4)
def ll(y,pp):return -(y*np.log(pp)+(1-y)*np.log(1-pp))
tr=S[S.season<=2025];te=S[S.season>=2026]
f=lambda par:ll(tr.y.values,p(par,tr)).mean()
r=minimize(f,[13.5,0.0],method="Nelder-Mead");print("fit a,b",r.x,"train ll",r.fun,"flat13.5 train",f([13.5,0]))
l0=ll(te.y.values,p([13.5,0],te));l1=ll(te.y.values,p(r.x,te))
d=l0-l1;gi=np.arange(len(te));v=[rng.integers(0,len(te),len(te)) for _ in range(2000)]
bm=[d[i].mean() for i in v];print("test n",len(te),"ll flat %.4f fitted %.4f gain %.5f CI [%.5f,%.5f]"%(l0.mean(),l1.mean(),d.mean(),*np.percentile(bm,[2.5,97.5])))
