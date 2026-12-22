"""Cycle 4 soccer learn-the-game. Guesses written BEFORE running:
G1 HT leader by 1 wins ~72% / draws ~19% / loses ~9%; leader by 2 wins ~93%.
G2 Closing draw price is calibrated within 1pt, but draws are slightly underpriced when draw prob >=28%.
G3 Favourite (closing >=65%) trailing by 1 at HT recovers a win ~22%, avoids defeat ~42%.
G4 ~55% of goals come in the 2nd half.
G5 HT lead adds information beyond the closing price (pregame logit + HT diff beats pregame alone out of time).
G6 Kalshi live price vs my live model on logged 12-20 games: market better than model late, model better early (guess).
"""
import pandas as pd,numpy as np,json,math
from sklearn.linear_model import LogisticRegression
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
d=d.dropna(subset=['FTHG','FTAG','HTHG','HTAG']).copy()
for c in [c for c in d.columns if c[:2] in ('PS','Av','B3') and c not in ('Div',)]: d[c]=pd.to_numeric(d[c],errors='coerce')
def pick(r,cols):
    for c in cols:
        if pd.notna(r.get(c)): return c
    return None
for tag,(h,dr,a) in {'PSC':('PSCH','PSCD','PSCA'),'AvgC':('AvgCH','AvgCD','AvgCA'),'B365C':('B365CH','B365CD','B365CA'),'PS':('PSH','PSD','PSA'),'B365':('B365H','B365D','B365A')}.items():
    if h in d: 
        ok=d[h].notna()&d[dr].notna()&d[a].notna()&(d[h]>1)
        if 'pH' not in d: d['pH']=np.nan;d['pD']=np.nan;d['pA']=np.nan
        m=d['pH'].isna()&ok
        s=1/d[h]+1/d[dr]+1/d[a]
        d.loc[m,'pH']=(1/d[h]/s)[m];d.loc[m,'pD']=(1/d[dr]/s)[m];d.loc[m,'pA']=(1/d[a]/s)[m]
d=d.dropna(subset=['pH']).copy()
print('matches',len(d),d.Date.min().date(),d.Date.max().date())
d['hd']=d.HTHG-d.HTAG; d['res']=np.sign(d.FTHG-d.FTAG)
# G1 leader by HT diff
print('G1 HT diff -> leader wins/draw/loses')
for k in (1,2,3):
    s=d[d.hd==k]; t=d[d.hd==-k]
    w=np.r_[(s.res==1).values,(t.res==-1).values]; dr=np.r_[(s.res==0).values,(t.res==0).values]
    print(' lead %d n=%d win %.3f draw %.3f lose %.3f'%(k,len(w),w.mean(),dr.mean(),1-w.mean()-dr.mean()))
# G2 draws calibration
d['yD']=(d.res==0).astype(int)
tr=d[d.Date<'2023-07-01'];te=d[d.Date>='2023-07-01']
print('G2 closing draw price calibration (train | test)')
for lo,hi in [(0,.2),(.2,.24),(.24,.27),(.27,.3),(.3,1)]:
    r=[]
    for x in (tr,te):
        b=x[(x.pD>=lo)&(x.pD<hi)]; r.append((len(b),b.yD.mean(),b.pD.mean(),(b.yD.mean()-b.pD.mean()),(b.yD.std()/len(b)**.5)))
    print(' pD[%.2f,%.2f) '%(lo,hi)+' | '.join('n%d hit%.3f pr%.3f diff%+.3f+/-%.3f'%t for t in r))
# G3 favourite trailing
fav=pd.concat([d[(d.pH>=.65)].assign(fd=lambda x:x.hd,fr=lambda x:x.res,fp=lambda x:x.pH),
               d[(d.pA>=.65)].assign(fd=lambda x:-x.hd,fr=lambda x:-x.res,fp=lambda x:x.pA)])
for hd in (-1,0,1):
    b=fav[fav.fd==hd]
    print('G3 fav(>=65%%) HT diff %+d n=%d win %.3f not-lose %.3f (pregame mean %.3f)'%(hd,len(b),(b.fr==1).mean(),(b.fr>=0).mean(),b.fp.mean()))
# G4 second-half goals
print('G4 share of goals in 2nd half %.3f'%(((d.FTHG+d.FTAG)-(d.HTHG+d.HTAG)).sum()/(d.FTHG+d.FTAG).sum()))
# G5 HT diff adds to closing price, OOT, home win
def feats(x):
    lh=np.log(x.pH/(1-x.pH)); return np.c_[lh,x.hd.clip(-3,3)]
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
y_tr=(tr.res==1).astype(int).values;y_te=(te.res==1).astype(int).values
m0=LogisticRegression(C=100).fit(feats(tr)[:,:1],y_tr);p0=m0.predict_proba(feats(te)[:,:1])[:,1]
m1=LogisticRegression(C=100).fit(feats(tr),y_tr);p1=m1.predict_proba(feats(te))[:,1]
dl=ll(p0,y_te)-ll(p1,y_te)
print('G5 HT-diff info (test n=%d) pregame-only ll %.4f, +HTdiff ll %.4f, gain %.4f CI +/-%.4f (HT info is obviously known only at HT; this measures the size of the update)'%(len(te),ll(p0,y_te).mean(),ll(p1,y_te).mean(),dl.mean(),1.96*dl.std()/len(dl)**.5))
# G6 Kalshi live vs model, logged games
rows=[json.loads(l) for l in open('soccer_log.jsonl')]
import collections
g=collections.defaultdict(list)
for r in rows: g[r['g']].append(r)
recs=[]
for k,v in g.items():
    lv=[r for r in v if r['ph']=='live']
    if not lv: continue
    last=max(lv,key=lambda r:(r['min'],r['t']))
    if last['min']<88: continue
    h,a=map(int,last['sc'].split('-'))
    names=[s[0][:-4] for s in v[0]['sides'] if s[0].endswith(' YES') and not s[0].startswith('Draw')]
    if len(names)<2: continue
    home,away=names[:2]
    def out(l):
        if l=='Draw YES': return h==a
        if l=='NO Draw': return h!=a
        if l.endswith(' YES'): return (h>a) if l[:-4]==home else (a>h)
        return not ((h>a) if l[3:]==home else (a>h))
    for r in lv:
        for s in r['sides']:
            if len(s)>=4: recs.append((k,r['min'],s[0],s[1],(s[2]+s[3])/2,int(out(s[0]))))
R=pd.DataFrame(recs,columns=['g','min','lbl','model','mid','y'])
print('G6 live rows',len(R),'games',R.g.nunique())
for lo,hi in [(0,30),(30,46),(46,60),(60,75),(75,95)]:
    b=R[(R['min']>=lo)&(R['min']<hi)]
    if len(b)==0: continue
    # one-per-game-per-5min thinning not needed; report both
    print(' min[%d,%d) n %d brier model %.4f market %.4f'%(lo,hi,len(b),((b.model-b.y)**2).mean(),((b.mid-b.y)**2).mean()))
# G6b: game-clustered CI on Brier difference (model minus market), all minutes, plus calibration slope
rng=np.random.default_rng(0)
R['d']=(R.model-R.y)**2-(R.mid-R.y)**2
gm=R.groupby('g').d.mean()
bs=[gm.sample(len(gm),replace=True,random_state=int(i)).mean() for i in range(2000)]
print('G6b model-minus-market Brier, game-clustered: %.4f CI %.4f..%.4f (games %d); positive = market better'%(gm.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),len(gm)))
for nm,col in [('model','model'),('market','mid')]:
    b=R[(R['min']>=60)]
    print(' calib',nm,[ '%.2f->%.2f(n%d)'%(x[col].mean(),x.y.mean(),len(x)) for _,x in b.groupby(pd.cut(b[col],[-.01,.1,.3,.7,.9,1.01]),observed=True)])
