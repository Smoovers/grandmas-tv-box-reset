"""Cycle 25 soccer learn-the-game #6: over/under 2.5 + 1X2 favourite-longshot vs the CLOSING price (fd_full 2012-2026; test = 2023-07+).
Guesses written BEFORE running:
G1 Devigged closing over-2.5 price is calibrated within 1.5 pts in every decile (OOT).
G2 Favourite-longshot bias in devigged closing 1X2: sides priced <10% win ~1 pt (relative ~10%) LESS than implied; sides >75% win >= implied.
G3 A Poisson total built from the 1X2 alone predicts P(over 2.5) within 3 pts on average but loses to the market O/U by >=0.005 log loss OOT (totals market has its own info).
G4 Adding the O/U price to the 1X2 (multinomial logit, fit on train) improves 1X2 log loss by <0.002 OOT (the 1X2 already contains it).
G5 Closing draw price calibrated within 1 pt for pD>=0.30 and pD<0.22.
G6 Home win rate fell >=2 pts from 2012-18 to 2023+ at the same closing price (home edge shrinking) -- tested as residual actual-minus-implied by era.
G7 League over-2.5 rate (trailing) adds nothing over the market O/U (dLL CI crosses 0).
"""
import pandas as pd,numpy as np
from scipy.stats import poisson
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(0)
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
for c in ['FTHG','FTAG']: d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna(subset=['FTHG','FTAG']).copy()
def devig(d,sets,names):
    for k in names: d[k]=np.nan
    for cs in sets:
        if not all(c in d for c in cs): continue
        for c in cs: d[c]=pd.to_numeric(d[c],errors='coerce')
        ok=d[list(cs)].notna().all(axis=1)&(d[cs[0]]>1)&d[names[0]].isna()
        s=sum(1/d[c] for c in cs)
        for k,c in zip(names,cs): d.loc[ok,k]=(1/d[c]/s)[ok]
devig(d,[('PSCH','PSCD','PSCA'),('AvgCH','AvgCD','AvgCA'),('B365CH','B365CD','B365CA')],['pH','pD','pA'])
devig(d,[('PC>2.5','PC<2.5'),('AvgC>2.5','AvgC<2.5'),('B365C>2.5','B365C<2.5')],['pO','pU'])
d=d.dropna(subset=['pH','pO']).sort_values('Date').reset_index(drop=True)
d['oot']=d.Date>='2023-07-01'; tr,te=d[~d.oot],d[d.oot]
print('n',len(d),'train',len(tr),'test',len(te))
d['over']=((d.FTHG+d.FTAG)>2.5).astype(int)
d['res']=np.where(d.FTHG>d.FTAG,0,np.where(d.FTHG==d.FTAG,1,2))
ll=lambda p,y:-np.log(np.clip(np.where(y==1,p,1-p),1e-9,1))
def ci(x,B=1000):
    n=len(x);b=[x[rng.integers(0,n,n)].mean() for _ in range(B)];return np.percentile(b,[2.5,97.5])
# G1
print('G1 over-2.5 decile calibration')
for nm,x in [('train',d[~d.oot]),('test',d[d.oot])]:
    q=pd.qcut(x.pO,10,duplicates='drop');g=x.groupby(q,observed=True).agg(n=('over','size'),imp=('pO','mean'),act=('over','mean'))
    print(nm);print(g.round(3).to_string()); print(' max |gap|',round((g.act-g.imp).abs().max(),3),' mean over rate',round(x.over.mean(),3),'implied',round(x.pO.mean(),3))
# G2 favourite-longshot, long format
L=pd.concat([pd.DataFrame(dict(oot=d.oot,p=d[k],w=(d.res==i).astype(int))) for i,k in enumerate(['pH','pD','pA'])])
L=L[:]
print('G2 1X2 devig implied vs actual by price bucket (all three outcomes; draw included)')
side=pd.concat([pd.DataFrame(dict(oot=d.oot,p=d.pH,w=(d.res==0).astype(int))),pd.DataFrame(dict(oot=d.oot,p=d.pA,w=(d.res==2).astype(int)))])
bins=[0,.1,.2,.3,.4,.5,.6,.75,1]
for nm,x in [('train',side[~side.oot]),('test',side[side.oot])]:
    g=x.groupby(pd.cut(x.p,bins),observed=True).agg(n=('w','size'),imp=('p','mean'),act=('w','mean'));g['gap']=g.act-g.imp;print(nm);print(g.round(3).to_string())
# G3 poisson from 1X2
g=np.arange(0.1,4.5,0.05);GH,GA=np.meshgrid(g,g);GH=GH.ravel();GA=GA.ravel();K=np.arange(0,12)
PH=poisson.pmf(K[:,None],GH[None]);PA=poisson.pmf(K[:,None],GA[None]);J=PH[:,None,:]*PA[None,:,:]
idx=np.arange(12);pw=(J*(idx[:,None]>idx[None])[:,:,None]).sum((0,1));pdr=(J*(idx[:,None]==idx[None])[:,:,None]).sum((0,1))
_,i=cKDTree(np.c_[pw,pdr]).query(d[['pH','pD']].values);d['ltot']=GH[i]+GA[i]
d['pP']=1-poisson.cdf(2,d.ltot)
tr,te=d[~d.oot],d[d.oot]
lm=ll(te.pO.values,te.over.values);lp=ll(te.pP.values,te.over.values)
print('G3 mean pred poisson',round(te.pP.mean(),3),'market',round(te.pO.mean(),3),'actual',round(te.over.mean(),3))
print(' LL market',lm.mean().round(4),'poisson-from-1X2',lp.mean().round(4),'diff (pois-mkt)',(lp-lm).mean().round(4),'CI',ci(lp-lm).round(4))
# recalibrated poisson (logit shift+slope fit on train)
lg=lambda p:np.log(p/(1-p))
m=LogisticRegression(C=1e6).fit(lg(np.clip(tr.pP,1e-4,1-1e-4)).values[:,None],tr.over);pc=m.predict_proba(lg(np.clip(te.pP,1e-4,1-1e-4)).values[:,None])[:,1]
lc=ll(pc,te.over.values);print(' recalibrated poisson LL',lc.mean().round(4),'diff vs market',(lc-lm).mean().round(4),'CI',ci(lc-lm).round(4))
# G4
def X(x,o):
    f=[np.log(x.pH/x.pA),np.log(x.pD/(1-x.pD))]
    if o: f.append(lg(x.pO))
    return np.c_[tuple(f)]
base=LogisticRegression(C=1e6,max_iter=500).fit(X(tr,0),tr.res);ext=LogisticRegression(C=1e6,max_iter=500).fit(X(tr,1),tr.res)
y=te.res.values
l0=-np.log(base.predict_proba(X(te,0))[np.arange(len(te)),y]);l1=-np.log(ext.predict_proba(X(te,1))[np.arange(len(te)),y])
raw=np.c_[te.pH,te.pD,te.pA];lr=-np.log(raw[np.arange(len(te)),y])
print('G4 1X2 LL raw devig',lr.mean().round(4),'refit',l0.mean().round(4),'refit+O/U',l1.mean().round(4),' gain from O/U',(l0-l1).mean().round(4),'CI',ci(l0-l1).round(4))
# G5
print('G5 draw calibration (test)')
x=te.assign(w=(te.res==1).astype(int))
for nm,msk in [('pD>=.30',x.pD>=.30),('.22-.30',(x.pD<.30)&(x.pD>=.22)),('pD<.22',x.pD<.22)]:
    z=x[msk];print(f' {nm}: n={len(z)} implied {z.pD.mean():.3f} actual {z.w.mean():.3f} gap {z.w.mean()-z.pD.mean():+.3f}')
# G6
print('G6 home win actual minus implied by era')
d['era']=pd.cut(d.Date.dt.year,[2011,2018,2019,2022,2026],labels=['12-18','19','20-22','23-26'])
for e,z in d.groupby('era',observed=True):
    print(f' {e}: n={len(z)} home win {np.mean(z.res==0):.3f} implied {z.pH.mean():.3f} gap {np.mean(z.res==0)-z.pH.mean():+.3f}  draw {np.mean(z.res==1):.3f} impl {z.pD.mean():.3f}  over {z.over.mean():.3f} impl {z.pO.mean():.3f}')
# G7
d['lg']=d.Div.fillna('?')
d=d.sort_values('Date');d['prev_over']=d.groupby('lg').over.transform(lambda s:s.shift().rolling(300,min_periods=100).mean())
t=d[d.oot&d.prev_over.notna()]
X0=lg(t.pO.values)[:,None];X1=np.c_[lg(t.pO.values),lg(t.prev_over.clip(.05,.95).values)]
dt=d[~d.oot&d.prev_over.notna()]
a=LogisticRegression(C=1e6).fit(lg(dt.pO.values)[:,None],dt.over);b=LogisticRegression(C=1e6).fit(np.c_[lg(dt.pO.values),lg(dt.prev_over.clip(.05,.95).values)],dt.over)
la=ll(a.predict_proba(X0)[:,1],t.over.values);lb=ll(b.predict_proba(X1)[:,1],t.over.values)
print('G7 trailing league over-rate added to O/U: gain',(la-lb).mean().round(4),'CI',ci(la-lb).round(4),'n',len(t),'coefs',b.coef_.round(3))
