"""Cycle 12 soccer learn-the-game #3 (historical closing odds, 2012-2026). Guesses written BEFORE running:
G1 Closing Over/Under 2.5 (devigged) is calibrated within 1 pt overall and per bucket, train and test (test = 2023-07+).
G2 Total goals are ~Poisson given the market's mean: if lam is solved from P(over2.5), Poisson predicts P(0-1 goals) and P(5+) within 1 pt of actual.
G3 Market draw prob is calibrated within 1 pt in the big-5 leagues (E0,SP1,D1,I1,F1) each; low-scoring leagues do NOT draw more than priced.
G4 Late Dec/early Jan holiday-congestion matches (Dec 20-Jan 5): home win rate and goals within 1.5 pts / 0.15 goals of the rest of the season, market tracks it.
G5 The heavy-favourite not-lose underpricing (cycle 8) is the same for home and away favourites (within 1.5 pts), and holds in the big-5 alone.
"""
import pandas as pd,numpy as np
from scipy.stats import poisson
from scipy.optimize import brentq
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
d=d.dropna(subset=['FTHG','FTAG']).copy()
def devig(cols_sets,out):
    for c in sum(cols_sets,()): 
        if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    for k in out: d[k]=np.nan
    for cs in cols_sets:
        if not all(c in d for c in cs): continue
        ok=d[list(cs)].notna().all(axis=1)&(d[cs[0]]>1)&d[out[0]].isna()
        s=sum(1/d[c] for c in cs)
        for k,c in zip(out,cs): d.loc[ok,k]=(1/d[c]/s)[ok]
devig([('PSCH','PSCD','PSCA'),('AvgCH','AvgCD','AvgCA'),('B365CH','B365CD','B365CA'),('PSH','PSD','PSA'),('B365H','B365D','B365A')],['pH','pD','pA'])
devig([('AvgC>2.5','AvgC<2.5'),('PC>2.5','PC<2.5'),('B365C>2.5','B365C<2.5'),('Avg>2.5','Avg<2.5'),('P>2.5','P<2.5'),('B365>2.5','B365<2.5')],['pO','pU'])
d['T']=d.FTHG+d.FTAG;d['res']=np.sign(d.FTHG-d.FTAG);d['oot']=d.Date>='2023-07-01'
se=lambda p,n:(p*(1-p)/max(n,1))**.5
print('G1 over2.5 calibration')
o=d.dropna(subset=['pO']).copy();o['y']=(o['T']>=3).astype(int);print(' n',len(o),'overall impl %.3f act %.3f'%(o.pO.mean(),o.y.mean()))
for oot in (False,True):
    s=o[o.oot==oot];print(' oot',oot,'n',len(s),'impl %.3f act %.3f'%(s.pO.mean(),s.y.mean()))
    for lo,hi in [(0,.35),(.35,.45),(.45,.55),(.55,.65),(.65,1)]:
        b=s[(s.pO>=lo)&(s.pO<hi)];print('   %.2f-%.2f n=%d impl %.3f act %.3f diff %+.3f+-%.3f'%(lo,hi,len(b),b.pO.mean(),b.y.mean(),b.y.mean()-b.pO.mean(),se(b.y.mean(),len(b))))
print('G2 Poisson shape given market mean')
o=o[(o.pO>.05)&(o.pO<.95)].copy()
f=lambda lam,p:1-poisson.cdf(2,lam)-p
o['lam']=[brentq(f,.05,12,args=(p,)) for p in o.pO]
for nm,fn,act in [('0-1 goals',lambda l:poisson.cdf(1,l),lambda t:t<=1),('0 goals',lambda l:poisson.pmf(0,l),lambda t:t==0),('5+ goals',lambda l:1-poisson.cdf(4,l),lambda t:t>=5),('4+',lambda l:1-poisson.cdf(3,l),lambda t:t>=4)]:
    pr=fn(o.lam);y=act(o['T']);print(' %-9s poisson %.4f actual %.4f diff %+.4f+-%.4f'%(nm,pr.mean(),y.mean(),y.mean()-pr.mean(),se(y.mean(),len(o))))
o['lb']=pd.cut(o.lam,[0,2.2,2.5,2.8,3.1,3.5,9])
print(' var/mean of total by implied lam bucket:');print(o.groupby('lb',observed=True).apply(lambda g:pd.Series({'n':len(g),'lam':g.lam.mean(),'actmean':g['T'].mean(),'var/mean':g['T'].var()/g['T'].mean()})).round(3).to_string())
print('G3 draw calibration by league (pD impl vs actual draw)')
m=d.dropna(subset=['pD']).copy();m['dr']=(m.res==0).astype(int)
big=['E0','SP1','D1','I1','F1']
rows=[]
for dv,g in m.groupby('Div'):
    if len(g)<1500: continue
    t=g[g.oot];rows.append((dv,len(g),g.pD.mean(),g.dr.mean(),len(t),t.pD.mean() if len(t) else np.nan,t.dr.mean() if len(t) else np.nan))
for r in sorted(rows,key=lambda r:r[3]-r[2]):print(' %-4s n=%5d impl %.3f act %.3f diff %+.3f | test n=%4d impl %.3f act %.3f diff %+.3f (se %.3f)'%(r[0],r[1],r[2],r[3],r[3]-r[2],r[4],r[5],r[6],r[6]-r[5],se(r[6],r[4]) if r[4] else 0))
print('G4 holiday congestion Dec20-Jan5 vs rest')
md=d.Date.dt.month*100+d.Date.dt.day;hol=(md>=1220)|(md<=105)
mm=m.copy();mm['hol']=hol[mm.index];dd=d.copy();dd['hol']=hol
for nm,x in (('big5',m[m.Div.isin(big)]),('all',m)):
    x=x.copy();x['hol']=hol[x.index]
    for h in (True,False):
        s=x[x.hol==h];print(' %-5s hol=%s n=%5d home act %.3f mkt %.3f | draw act %.3f mkt %.3f | goals %.3f'%(nm,h,len(s),(s.res==1).mean(),s.pH.mean(),s.dr.mean(),s.pD.mean(),s['T'].mean()))
x=m[m.Div.isin(big)].copy();x['hol']=hol[x.index];a,b=x[x.hol],x[~x.hol]
print(' big5 home diff %+.3f+-%.3f, goals diff %+.3f+-%.3f'%((a.res==1).mean()-(b.res==1).mean(),(se((a.res==1).mean(),len(a))**2+se((b.res==1).mean(),len(b))**2)**.5,a['T'].mean()-b['T'].mean(),(a['T'].var()/len(a)+b['T'].var()/len(b))**.5))
print('G5 not-lose underpricing: home vs away favs, big5 vs all')
for scope,sc in (('all',m),('big5',m[m.Div.isin(big)])):
    for side in ('H','A'):
        p=sc.pH+sc.pD if side=='H' else sc.pA+sc.pD;y=(sc.res>=0) if side=='H' else (sc.res<=0)
        for lo,hi in [(.8,.9),(.9,1)]:
            k=(p>=lo)&(p<hi);yy=y[k].astype(float);pp=p[k]
            tr=sc.oot[k]
            r=[]
            for oot in (False,True):
                q=tr==oot;r.append('n=%d diff %+.3f+-%.3f'%(q.sum(),yy[q].mean()-pp[q].mean(),se(yy[q].mean(),q.sum())))
            print(' %-4s %s %.1f-%.1f train %s | test %s'%(scope,side,lo,hi,r[0],r[1]))
print('FOLLOWUP by season (July-June): over2.5 and draw, actual minus market')
d['seas']=np.where(d.Date.dt.month>=7,d.Date.dt.year,d.Date.dt.year-1)
oo=d.dropna(subset=['pO']);mm2=d.dropna(subset=['pD'])
for s in range(2016,2027):
    a=oo[oo.seas==s];b=mm2[mm2.seas==s];bb=b[b.Div.isin(big)]
    if len(a)<500: continue
    print(' %d over n=%5d act-mkt %+.3f+-%.3f | draw all n=%5d %+.3f+-%.3f | draw big5 n=%4d %+.3f+-%.3f | goals %.3f'%(s,len(a),(a['T']>=3).mean()-a.pO.mean(),se(.5,len(a)),len(b),(b.res==0).mean()-b.pD.mean(),se(.25,len(b)),len(bb),(bb.res==0).mean()-bb.pD.mean(),se(.25,len(bb)),a['T'].mean()))
print('ADAPTIVE: shift pO logit by previous-season bias, test seasons 2024-2026 (log loss, + = worse than raw market)')
from scipy.special import logit,expit
oo=oo.copy();oo['y']=(oo['T']>=3).astype(float);tot=[]
for s in (2024,2025,2026):
    prev=oo[oo.seas==s-1];cur=oo[oo.seas==s]
    sh=logit(prev.y.mean())-logit(prev.pO.mean())
    p0=cur.pO.clip(1e-3,1-1e-3);p1=expit(logit(p0)+sh)
    l=lambda p:-(cur.y*np.log(p)+(1-cur.y)*np.log(1-p))
    diff=(l(p1)-l(p0));tot.append(diff)
    print(' %d shift %+.3f logloss diff %+.5f +-%.5f'%(s,sh,diff.mean(),diff.std()/len(diff)**.5))
t=pd.concat(tot);print(' pooled %+.5f +-%.5f'%(t.mean(),t.std()/len(t)**.5))
