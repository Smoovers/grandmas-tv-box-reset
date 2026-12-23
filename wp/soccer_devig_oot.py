"""Post-hoc follow-up to learn6 G2 (proportional devig underrates favourites): does a power devig (p_i^k/sum, k fit on train) beat proportional OOT? closing 1X2, test=2023-07+; CI by bootstrap over matches."""
import pandas as pd,numpy as np
rng=np.random.default_rng(1)
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
for c in ['FTHG','FTAG']: d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna(subset=['FTHG','FTAG'])
O=np.full((len(d),3),np.nan)
for cs in [('PSCH','PSCD','PSCA'),('AvgCH','AvgCD','AvgCA'),('B365CH','B365CD','B365CA')]:
    if not all(c in d for c in cs): continue
    x=d[list(cs)].apply(pd.to_numeric,errors='coerce').values
    ok=np.isnan(O[:,0])&~np.isnan(x).any(1)&(x[:,0]>1);O[ok]=x[ok]
m=~np.isnan(O[:,0]);d=d[m];O=O[m];y=np.where(d.FTHG>d.FTAG,0,np.where(d.FTHG==d.FTAG,1,2))
oot=(d.Date>='2023-07-01').values
def pw(k):
    q=(1/O)**k;return q/q.sum(1,keepdims=True)
ll=lambda p,msk:-np.log(p[msk][np.arange(msk.sum()),y[msk]])
ks=np.arange(0.85,1.0001,0.01)+0.0
best=min(np.arange(0.95,1.30,0.01),key=lambda k:ll(pw(k),~oot).mean())
print('train-best k',round(best,2))
for nm,k in [('prop k=1',1.0),('power train-best',best)]:
    print(nm,'test LL',ll(pw(k),oot).mean().round(5))
a=ll(pw(1.0),oot);b=ll(pw(best),oot);g=a-b
bs=[g[rng.integers(0,len(g),len(g))].mean() for _ in range(2000)]
print('gain power vs prop',g.mean().round(5),'CI',np.percentile(bs,[2.5,97.5]).round(5),'n',len(g))
# favourite bucket gap after power
p=pw(best);pp=pw(1.0)
for nm,P in [('prop',pp),('power',p)]:
    mx=P[oot].max(1);w=(P[oot].argmax(1)==y[oot]);
    for lo,hi in [(.6,.75),(.75,1)]:
        s=(mx>lo)&(mx<=hi);print(nm,f'fav {lo}-{hi}: n={s.sum()} implied {mx[s].mean():.3f} actual {w[s].mean():.3f}')
