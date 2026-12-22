"""NFL totals: does the previous season's (total - line) residual predict the next season's? Walk-forward 2019-2026. Arg games.csv.
Guess (before): residual persistence ~0 (market catches up), so shifting the line by last season's resid does NOT improve log loss out of time (CI crosses 0)."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
rng=np.random.default_rng(5)
g=pd.read_csv(sys.argv[1]);g=g[(g.game_type=='REG')&g.total.notna()&g.total_line.notna()&(g.season>=2018)].copy();g['e']=g.total-g.total_line
sd=g.e.std();print("sd of e %.2f"%sd)
def ll(p,y):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
g=g[g.e!=0];g['y']=(g.e>0).astype(float)
rows=[]
for s in range(2019,2027):
    prev=g[g.season==s-1].e.mean();x=g[g.season==s].copy()
    x['p0']=.5;x['p1']=norm.cdf(prev/sd);x['prev']=prev;rows.append(x)
t=pd.concat(rows)
d=(ll(t.p1,t.y)-ll(t.p0,t.y)).values
m=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
print("shift-by-last-season minus 50/50: %.5f (%.5f..%.5f) n=%d"%(d.mean(),*np.percentile(m,[2.5,97.5]),len(d)))
print(t.groupby('season').agg(prev=('prev','first'),resid=('e','mean'),over=('y','mean')).round(3))
print("corr(prev season resid, this season resid) over 8 pairs:",np.corrcoef(t.groupby('season').prev.first(),t.groupby('season').e.mean())[0,1].round(2))
