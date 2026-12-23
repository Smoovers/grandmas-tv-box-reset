"""Cycle 20 soccer learn-the-game #5: half-time state vs the closing price (closing 1X2 devig 2012-2026; HT scores; test = 2023-07+).
Guesses written BEFORE running:
G1 Team leading 1-0 at HT wins ~68% overall (draw ~20%, lose ~12%); a pre-match favourite (devig>=60%) leading 1-0 wins ~85%, an underdog (<=25%) leading 1-0 wins ~45%.
G2 A pre-match favourite (>=60%) trailing 0-1 at HT still wins ~25% (draws ~28%).
G3 0-0 at HT ends in a draw ~38% of the time, and ~45% when the closing draw prob was >=30%.
G4 Second half has more goals than the first: 2H share ~55%.
G5 A closing-price-implied Poisson model (lambda from 1X2, 2H share fitted on train) predicting the FT result from the HT score is as good as an empirical HT-state x favourite-bucket table (|dLL|<0.003, OOT), i.e. the closing price already says all there is to say about pre-match strength and the HT score adds the rest mechanically.
"""
import pandas as pd,numpy as np
from scipy.stats import poisson
from scipy.spatial import cKDTree
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
for c in ['FTHG','FTAG','HTHG','HTAG']: d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna(subset=['FTHG','FTAG','HTHG','HTAG']).copy()
for k in ['pH','pD','pA']: d[k]=np.nan
for cs in [('PSCH','PSCD','PSCA'),('AvgCH','AvgCD','AvgCA'),('B365CH','B365CD','B365CA'),('PSH','PSD','PSA'),('B365H','B365D','B365A')]:
    if not all(c in d for c in cs): continue
    for c in cs: d[c]=pd.to_numeric(d[c],errors='coerce')
    ok=d[list(cs)].notna().all(axis=1)&(d[cs[0]]>1)&d.pH.isna()
    s=sum(1/d[c] for c in cs)
    for k,c in zip(['pH','pD','pA'],cs): d.loc[ok,k]=(1/d[c]/s)[ok]
d=d.dropna(subset=['pH']).sort_values('Date').reset_index(drop=True)
d['oot']=d.Date>='2023-07-01'
tr,te=d[~d.oot],d[d.oot]
print('n',len(d),'train',len(tr),'test',len(te))
# lambda grid
g=np.arange(0.1,4.5,0.05);GH,GA=np.meshgrid(g,g);GH=GH.ravel();GA=GA.ravel()
K=np.arange(0,12)
PH=poisson.pmf(K[:,None],GH[None]);PA=poisson.pmf(K[:,None],GA[None])
J=PH[:,None,:]*PA[None,:,:]
idx=np.arange(12);w=(idx[:,None]>idx[None])[:,:,None];dr=(idx[:,None]==idx[None])[:,:,None]
pw=(J*w).sum((0,1));pd_=(J*dr).sum((0,1))
tree=cKDTree(np.c_[pw,pd_])
_,i=tree.query(d[['pH','pD']].values)
d['lh']=GH[i];d['la']=GA[i]
# G4
fh=d.HTHG+d.HTAG;sh=(d.FTHG+d.FTAG)-fh
print('G4 2H share',round(sh.sum()/(sh.sum()+fh.sum()),4),'train',round(sh[~d.oot].sum()/(sh[~d.oot].sum()+fh[~d.oot].sum()),4),'test',round(sh[d.oot].sum()/(sh[d.oot].sum()+fh[d.oot].sum()),4))
d['res']=np.where(d.FTHG>d.FTAG,'H',np.where(d.FTHG<d.FTAG,'A','D'))
def sec(x,name):
    n=len(x);print(f' {name}: n={n} win {np.mean(x.res=="W"):.3f} draw {np.mean(x.res=="D"):.3f} lose {np.mean(x.res=="L"):.3f}')
# team-perspective long rows with HT lead
L=[]
for side in 'HA':
    h=side=='H'
    t=pd.DataFrame(dict(date=d.Date,oot=d.oot,pw=d.pH if h else d.pA,pdraw=d.pD,ht=(d.HTHG-d.HTAG) if h else (d.HTAG-d.HTHG),
        ft=(d.FTHG-d.FTAG) if h else (d.FTAG-d.FTHG),lf=d.lh if h else d.la,la=d.la if h else d.lh))
    L.append(t)
L=pd.concat(L,ignore_index=True)
L['res']=np.where(L.ft>0,'W',np.where(L.ft<0,'L','D'))
for part,nm in [(L,'all'),(L[~L.oot],'train'),(L[L.oot],'test')]:
    print('G1/G2/G3',nm)
    a=part[part.ht==1];sec(a,'lead 1 at HT all')
    sec(a[a.pw>=.6],'  fav>=60% leading 1-0');sec(a[a.pw<=.25],'  dog<=25% leading 1-0')
    b=part[(part.ht==-1)&(part.pw>=.6)];sec(b,'fav>=60% trailing 0-1 at HT')
    z=d if nm=='all' else (d[~d.oot] if nm=='train' else d[d.oot])
    z0=z[(z.HTHG==0)&(z.HTAG==0)]
    print(f' 0-0 at HT: n={len(z0)} FT draw {np.mean(z0.res=="D"):.3f}; draw prob>=.30 -> {np.mean(z0[z0.pD>=.3].res=="D"):.3f} (n={int((z0.pD>=.3).sum())})')
# G5 models, from home perspective, outcomes H/D/A
s2=sh[~d.oot].sum()/(sh[~d.oot].sum()+fh[~d.oot].sum())
def model_probs(r):
    f=s2
    lh,la=r.lh*f,r.la*f
    a=np.arange(0,10);p=np.outer(poisson.pmf(a,lh),poisson.pmf(a,la))
    m=(r.HTHG-r.HTAG)+a[:,None]-a[None,:]
    return np.array([p[m>0].sum(),p[m==0].sum(),p[m<0].sum()])
te=d[d.oot].copy();trn=d[~d.oot].copy()
MP=np.array([model_probs(r) for r in te.itertuples()])
# empirical table: HT diff (clipped -2..2) x fav bucket of home win prob
def bucket(p): return np.digitize(p,[.2,.35,.5,.65,.8])
def key(x): return [f'{a}_{b}' for a,b in zip(np.clip(x.HTHG-x.HTAG,-2,2).astype(int),bucket(x.pH))]
trn['k']=key(trn);te['k']=key(te)
tab=trn.groupby('k').res.value_counts(normalize=True).unstack().fillna(0)
tab=tab.reindex(columns=list('HDA')).fillna(0)
cnt=trn.groupby('k').size()
EP=np.array([list(tab.loc[k].values) if k in tab.index else [1/3]*3 for k in te.k])
EP=np.clip(EP,.01,.99);EP=EP/EP.sum(1,keepdims=True)
Y=np.c_[te.res=='H',te.res=='D',te.res=='A'].astype(float)
def ll(P): return -(Y*np.log(P)).sum(1)
def br(P): return ((P-Y)**2).sum(1)
mm=np.clip(MP,.001,1);mm=mm/mm.sum(1,keepdims=True)
l1,l2=ll(mm),ll(EP);dl=l2-l1
print('G5 test n',len(te),'LL implied-Poisson',l1.mean().round(4),'empirical table',l2.mean().round(4),'table minus Poisson',dl.mean().round(4),'+/-',(1.96*dl.std()/len(dl)**.5).round(4))
b1,b2=br(mm),br(EP);db=b2-b1
print(' Brier Poisson',b1.mean().round(4),'table',b2.mean().round(4),'diff',db.mean().round(4),'+/-',(1.96*db.std()/len(db)**.5).round(4))
# calibration of Poisson at HT state: lead-1 home, by fav bucket - predicted vs actual home win
for lab,m in [('HT home +1',(te.HTHG-te.HTAG)==1),('HT home -1',(te.HTHG-te.HTAG)==-1),('HT 0-0',(te.HTHG==0)&(te.HTAG==0))]:
    mk=m.values;print(f' {lab} n={mk.sum()} pred H/D/A',MP[mk].mean(0).round(3),'actual',Y[mk].mean(0).round(3))
# G6 (added after seeing G5 miscalibration at lead states, labelled post-hoc): scale 2H rates for leader/trailer, fit on train only, test OOT
def probs(df,kl,kt,f=s2):
    out=np.zeros((len(df),3))
    a=np.arange(0,10)
    for j,r in enumerate(df.itertuples()):
        dd=r.HTHG-r.HTAG
        mh,ma=(kt,kl) if dd<0 else ((kl,kt) if dd>0 else (1,1))
        # leader scaling: lh scaled kl if home leads else kt
        lh=r.lh*f*mh;la=r.la*f*ma
        p=np.outer(poisson.pmf(a,lh),poisson.pmf(a,la));m=dd+a[:,None]-a[None,:]
        out[j]=[p[m>0].sum(),p[m==0].sum(),p[m<0].sum()]
    return out
sub=trn[trn.Date>='2019-07-01'].sample(15000,random_state=1)
Ys=np.c_[sub.res=='H',sub.res=='D',sub.res=='A'].astype(float)
best=None
for kl in [0.8,0.9,1.0,1.1,1.2]:
    for kt in [0.9,1.0,1.1,1.2,1.3]:
        P=np.clip(probs(sub,kl,kt),.001,1);P/=P.sum(1,keepdims=True)
        v=-(Ys*np.log(P)).sum(1).mean()
        if best is None or v<best[0]: best=(v,kl,kt)
print('G6 train fit (leader x, trailer x):',best)
_,kl,kt=best
P2=np.clip(probs(te,kl,kt),.001,1);P2/=P2.sum(1,keepdims=True)
l3=ll(P2);d3=l1-l3
print('G6 test LL scaled',l3.mean().round(4),'vs plain Poisson',l1.mean().round(4),'gain',d3.mean().round(4),'+/-',(1.96*d3.std()/len(d3)**.5).round(4))
for lab,m in [('HT home +1',(te.HTHG-te.HTAG)==1),('HT home -1',(te.HTHG-te.HTAG)==-1)]:
    mk=m.values;print(f' {lab} pred(scaled) H/D/A',P2[mk].mean(0).round(3),'actual',Y[mk].mean(0).round(3))
# G7: existing live model rule (exp(-0.10*lead) on both sides, leader x0.905 / trailer x1.105 at lead 1) vs fitted asymmetric 0.9/1.2 (OOT)
import math
Pe=np.clip(probs(te,math.exp(-0.10),math.exp(0.10)),.001,1);Pe/=Pe.sum(1,keepdims=True)
le=ll(Pe);d7=le-l3
print('G7 test LL existing rule(0.905/1.105)',le.mean().round(4),'fitted 0.9/1.2',l3.mean().round(4),'fitted gain over existing',d7.mean().round(4),'+/-',(1.96*d7.std()/len(d7)**.5).round(4),'; existing vs plain gain',(l1-le).mean().round(4))
for kl2,kt2 in [(0.9,1.1),(0.9,1.3),(0.85,1.2)]:
    Pq=np.clip(probs(te,kl2,kt2),.001,1);Pq/=Pq.sum(1,keepdims=True);print('  grid',kl2,kt2,'LL',ll(Pq).mean().round(4))
