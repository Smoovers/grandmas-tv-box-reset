"""OOT test: does recalibrating devigged closing not-lose prob (logit slope/intercept fit on <2023-07) beat raw on 2023-07+? Game-clustered bootstrap."""
import pandas as pd,numpy as np
from sklearn.linear_model import LogisticRegression
exec(open('wp/soccer_learn2.py').read().split("print('n'")[0])
rows=[]
for side in ('H','A'):
    p=(d.pH+d.pD) if side=='H' else (d.pA+d.pD)
    y=(d.res>=0) if side=='H' else (d.res<=0)
    rows.append(pd.DataFrame({'gid':d.index,'p':p.clip(.01,.99),'y':y.astype(int),'oot':d.Date>='2023-07-01'}))
nl=pd.concat(rows);nl['x']=np.log(nl.p/(1-nl.p))
tr=nl[~nl.oot];te=nl[nl.oot]
m=LogisticRegression(C=1e6).fit(tr[['x']],tr.y);print('slope %.3f int %.3f'%(m.coef_[0][0],m.intercept_[0]))
q=m.predict_proba(te[['x']])[:,1]
ll=lambda p,y:-(y*np.log(p)+(1-y)*np.log(1-p))
te=te.assign(d=ll(te.p.values,te.y.values)-ll(q,te.y.values))  # positive = recal better
g=te.groupby('gid').d.sum();n=len(te)
rng=np.random.default_rng(0);v=g.values
bs=[v[rng.integers(0,len(v),len(v))].sum()/n for _ in range(1000)]
print('OOT mean logloss gain (raw-recal) %.5f CI %.5f..%.5f'%(v.sum()/n,*np.percentile(bs,[2.5,97.5])))
hi=te[te.p>=.8];gh=hi.groupby('gid').d.sum().values
bs=[gh[rng.integers(0,len(gh),len(gh))].sum()/len(hi) for _ in range(1000)]
print('sides p>=.8 n=%d gain %.5f CI %.5f..%.5f'%(len(hi),gh.sum()/len(hi),*np.percentile(bs,[2.5,97.5])))
