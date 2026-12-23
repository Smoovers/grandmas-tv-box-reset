"""Soccer learn-the-game #7: opening vs closing price, line movement, referees, late season, weekday.
Guesses written BEFORE running:
1. Pinnacle close beats Pinnacle open on 1X2 log loss by >=0.002 OOT (market learns toward kickoff). 
2. Given the close, the open-to-close move adds nothing (slope of outcome on move ~0, |t|<2): close is a sufficient statistic.
3. Referee's prior-season-and-before mean cards per game predicts this game's cards (corr >= 0.25), but adds <0.001 ll to 1X2 beyond the close.
4. Last 3 matchdays of a season: draw rate within 1.5 pts of the closing draw price.
5. Weekday/weekend: home win minus implied within 1 pt on every weekday (market prices it).
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False)
d['Date']=pd.to_datetime(d['Date'],dayfirst=True,errors='coerce')
d=d.dropna(subset=['Date','FTR'])
rng=np.random.default_rng(7)
def dv(h,dr,a):
    p=np.stack([1/h,1/dr,1/a],1); return p/p.sum(1,keepdims=True)
Y=d['FTR'].map({'H':0,'D':1,'A':2})
def ll(p,y): return -np.log(np.clip(p[np.arange(len(y)),y],1e-9,1))
def ci(x,B=2000):
    x=np.asarray(x);n=len(x);m=[x[rng.integers(0,n,n)].mean() for _ in range(B)]
    return x.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
test=d['Date']>='2023-07-01'
# 1/2: open vs close Pinnacle
m=d[['PSH','PSD','PSA','PSCH','PSCD','PSCA']].notna().all(1)
s=d[m].copy(); y=Y[m].astype(int).values; t=(s['Date']>='2023-07-01').values
po=dv(s.PSH.values,s.PSD.values,s.PSA.values); pc=dv(s.PSCH.values,s.PSCD.values,s.PSCA.values)
print("pinnacle rows",len(s),"test",t.sum())
dl=ll(po,y)-ll(pc,y)
for nm,mask in [('all',np.ones(len(s),bool)),('train',~t),('test',t)]:
    print("G1 open-minus-close ll",nm,mask.sum(),"%.4f [%.4f,%.4f]"%ci(dl[mask]))
# G2: slope of outcome on move given close (home-win and away-win logit)
import statsmodels.api as sm
mv=np.log(pc/po)  # per outcome
for k,nm in [(0,'H'),(2,'A'),(1,'D')]:
    yy=(y==k).astype(float)
    X=sm.add_constant(np.column_stack([np.log(pc[:,k]/(1-pc[:,k])), (np.log(pc[:,k])-np.log(po[:,k]))]))
    for nm2,mask in [('train',~t),('test',t)]:
        r=sm.Logit(yy[mask],X[mask]).fit(disp=0)
        print("G2",nm,nm2,"move coef %.3f se %.3f (close-logit coef %.3f)"%(r.params[2],r.bse[2],r.params[1]))
# big moves: close-open >=3 pts toward home
for nm2,mask in [('test',t)]:
    for k,nm in [(0,'H'),(2,'A')]:
        dm=pc[:,k]-po[:,k]
        for lo,hi in [(0.03,1),(-1,-0.03)]:
            sel=mask&(dm>=lo)&(dm<hi) if lo>0 else mask&(dm<=hi*-1*-1)&(dm<=-0.03)
            if sel.sum()<50: continue
            hit=(y[sel]==k).mean(); print("G2b",nm,"move",("up>=3" if lo>0 else "down>=3"),"n",sel.sum(),"open %.3f close %.3f hit %.3f"%(po[sel,k].mean(),pc[sel,k].mean(),hit))
# G3 referee
r=d[d.Referee.notna()&d.HY.notna()&d.AY.notna()].sort_values('Date').copy()
r['cards']=r.HY+r.AY+2*(r.HR.fillna(0)+r.AR.fillna(0))
g=r.groupby('Referee')['cards']
r['prior_mean']=g.transform(lambda x:x.shift().expanding().mean()); r['prior_n']=g.cumcount()
r['lg']=r.groupby('Div')['cards'].transform(lambda x:x.shift().expanding().mean())
q=r[(r.prior_n>=20)&r.lg.notna()]
print("G3 corr prior ref mean vs cards, n",len(q),"%.3f"%np.corrcoef(q.prior_mean,q.cards)[0,1],"| within-league corr of (ref-lg) vs (cards-lg) %.3f"%np.corrcoef(q.prior_mean-q.lg,q.cards-q.lg)[0,1])
# referee 'card-heavy' vs home win beyond close
rr=q[q[['PSCH','PSCD','PSCA']].notna().all(1)&(q.Date>='2019-01-01')].copy()
pcr=dv(rr.PSCH.values,rr.PSCD.values,rr.PSCA.values); yr=rr.FTR.map({'H':0,'D':1,'A':2}).astype(int).values
hv=((rr.prior_mean-rr.lg)>=rr.groupby('Div').apply(lambda x:(x.prior_mean-x.lg).quantile(.75)).reindex(rr.Div).values).values
for nm,sel in [('card-heavy refs',hv),('others',~hv)]:
    print("G3b",nm,"n",sel.sum(),"home hit-implied %+.3f"%((yr[sel]==0).mean()-pcr[sel,0].mean()),"away %+.3f"%((yr[sel]==2).mean()-pcr[sel,2].mean()),"draw %+.3f"%((yr[sel]==1).mean()-pcr[sel,1].mean()))
# G4 late season: last 3 matchdays per Div-season by date rank
mm=d[d[['PSCH','PSCD','PSCA']].notna().all(1)].copy()
mm['rk']=mm.groupby(['Div','season'])['Date'].rank(method='dense',ascending=False)
mm['lastday']=mm.groupby(['Div','season'])['Date'].transform('max')
mm['late']=(mm['lastday']-mm['Date']).dt.days<=14
pcm=dv(mm.PSCH.values,mm.PSCD.values,mm.PSCA.values); ym=mm.FTR.map({'H':0,'D':1,'A':2}).astype(int).values
tm=(mm.Date>='2023-07-01').values
for nm,sel in [('late14d',mm.late.values),('rest',~mm.late.values)]:
    for per,pm in [('all',np.ones(len(mm),bool)),('test',tm)]:
        s2=sel&pm
        print("G4",nm,per,"n",s2.sum(),"draw hit %.3f implied %.3f diff %+.3f | home diff %+.3f | goals/g %.2f"%((ym[s2]==1).mean(),pcm[s2,1].mean(),(ym[s2]==1).mean()-pcm[s2,1].mean(),(ym[s2]==0).mean()-pcm[s2,0].mean(),(mm.FTHG+mm.FTAG).values[s2].mean()))
# G5 weekday
mm['wd']=mm.Date.dt.dayofweek
for w in range(7):
    s2=(mm.wd.values==w)&tm
    if s2.sum()<200: continue
    print("G5 wd",w,"test n",s2.sum(),"home diff %+.3f draw diff %+.3f"%((ym[s2]==0).mean()-pcm[s2,0].mean(),(ym[s2]==1).mean()-pcm[s2,1].mean()))
# G6 (post-hoc, after seeing late-season goals 2.88 vs 2.64): is it priced in the close O/U 2.5?
o=mm[mm[['PC>2.5','PC<2.5']].notna().all(1)].copy()
po_=(1/o['PC>2.5'])/((1/o['PC>2.5'])+(1/o['PC<2.5'])); ov=((o.FTHG+o.FTAG)>2.5).astype(float)
for nm,sel in [('late14d',o.late.values),('rest',~o.late.values)]:
    x=(ov-po_).values[sel]; print("G6",nm,"n",sel.sum(),"over hit-implied %+.4f [%.4f,%.4f]"%ci(x),"goals %.2f"%(o.FTHG+o.FTAG).values[sel].mean())
# same, matched by league-season (late minus rest within Div-season), to avoid league mix
o['res']=ov-po_
g=o.groupby(['Div','season','late'])['res'].mean().unstack(); g=g.dropna(); print("G6 within-leagueseason late-minus-rest %+.4f (n=%d, se %.4f)"%((g[True]-g[False]).mean(),len(g),(g[True]-g[False]).std()/np.sqrt(len(g))))
# G6b out-of-time split of the late-season over effect (era from season start year)
g2=g.copy(); g2['d']=g2[True]-g2[False]; g2=g2.reset_index(); g2['yr']=g2.season.astype(str).str[:4].astype(int)
for nm,s in [('<=2021',g2.yr<=2021),('>=2022',g2.yr>=2022)]:
    x=g2.d[s]; print("G6b",nm,"n",len(x),"mean %+.4f se %.4f"%(x.mean(),x.std()/np.sqrt(len(x))))
