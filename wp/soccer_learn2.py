"""Cycle 8 soccer learn-the-game #2 (historical, closing odds). Guesses written BEFORE running:
G1 Home win rate 2023-07+ is ~2 pts below 2012-19, and closing odds track it (market mean pH within 1 pt of actual each period).
G2 NOT-LOSE tier (closing pH+pD or pA+pD) in 0.80-0.95 buckets is calibrated within 1 pt; short prices slightly UNDERpriced (actual >= implied by ~0.5).
G3 HT leader by 1 not-loses ~91% when home, ~85% when away.
G4 Trailing team scores more in 2nd half than the leader (+0.15 goals).
G5 Level 0-0 at HT ends in a draw ~47%; level 1-1 ~45%.
"""
import pandas as pd,numpy as np
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False,parse_dates=['Date'])
d=d.dropna(subset=['FTHG','FTAG','HTHG','HTAG']).copy()
d['pH']=np.nan;d['pD']=np.nan;d['pA']=np.nan
for h,dr,a in [('PSCH','PSCD','PSCA'),('AvgCH','AvgCD','AvgCA'),('B365CH','B365CD','B365CA'),('PSH','PSD','PSA'),('B365H','B365D','B365A')]:
    if h not in d: continue
    for c in (h,dr,a): d[c]=pd.to_numeric(d[c],errors='coerce')
    ok=d[h].notna()&d[dr].notna()&d[a].notna()&(d[h]>1)&d.pH.isna()
    s=1/d[h]+1/d[dr]+1/d[a]
    d.loc[ok,'pH']=(1/d[h]/s)[ok];d.loc[ok,'pD']=(1/d[dr]/s)[ok];d.loc[ok,'pA']=(1/d[a]/s)[ok]
d=d.dropna(subset=['pH']).copy()
d['res']=np.sign(d.FTHG-d.FTAG);d['hd']=d.HTHG-d.HTAG
print('n',len(d),d.Date.min().date(),d.Date.max().date())
se=lambda p,n:(p*(1-p)/n)**.5
print('G1 period: actual home/draw/away vs market mean')
for lab,m in [('2012-16',d.Date<'2017-01-01'),('2017-19',(d.Date>='2017-01-01')&(d.Date<'2020-03-01')),('covid 20-21',(d.Date>='2020-03-01')&(d.Date<'2021-07-01')),('2021-23',(d.Date>='2021-07-01')&(d.Date<'2023-07-01')),('2023-07+',d.Date>='2023-07-01')]:
    s=d[m];print(' %-12s n=%6d home %.3f (mkt %.3f) draw %.3f (mkt %.3f) away %.3f (mkt %.3f)'%(lab,len(s),(s.res==1).mean(),s.pH.mean(),(s.res==0).mean(),s.pD.mean(),(s.res==-1).mean(),s.pA.mean()))
# G2 not-lose
rows=[]
for side in ('H','A'):
    p=d.pH+d.pD if side=='H' else d.pA+d.pD
    y=(d.res>=0) if side=='H' else (d.res<=0)
    rows.append(pd.DataFrame({'p':p,'y':y.astype(int),'oot':d.Date>='2023-07-01'}))
nl=pd.concat(rows)
print('G2 not-lose calibration (bucket: n, implied, actual, diff+-se) train | test')
for lo,hi in [(.6,.7),(.7,.8),(.8,.85),(.85,.9),(.9,.95),(.95,1)]:
    out=[]
    for oot in (False,True):
        s=nl[(nl.p>=lo)&(nl.p<hi)&(nl.oot==oot)]
        out.append('n=%d imp %.3f act %.3f diff %+.3f+-%.3f'%(len(s),s.p.mean(),s.y.mean(),s.y.mean()-s.p.mean(),se(s.y.mean(),len(s))))
    print(' %.2f-%.2f  '%(lo,hi),' | '.join(out))
# G3
print('G3 HT leader by 1 not-lose')
h=d[d.hd==1];a=d[d.hd==-1]
for lab,s,y in [('home leads',h,(h.res>=0)),('away leads',a,(a.res<=0))]:
    print(' %s n=%d not-lose %.3f win %.3f'%(lab,len(s),y.mean(),((s.res==1) if lab[0]=='h' else (s.res==-1)).mean()))
# same, controlling closing: leader's closing win prob
for lab,s,pw,y in [('home leads',h,h.pH,(h.res>=0)),('away leads',a,a.pA,(a.res<=0))]:
    for lo,hi in [(0,.3),(.3,.5),(.5,1)]:
        m=(pw>=lo)&(pw<hi); print('   %s closing win prob %.1f-%.1f n=%d not-lose %.3f'%(lab,lo,hi,m.sum(),y[m].mean()))
# G4
s2h=d.FTHG-d.HTHG;s2a=d.FTAG-d.HTAG
ld=np.where(d.hd>0,s2h,np.where(d.hd<0,s2a,np.nan));tr=np.where(d.hd>0,s2a,np.where(d.hd<0,s2h,np.nan))
m=d.hd!=0;diff=(tr-ld)[m.values]
print('G4 2nd-half goals trailer minus leader: %+.3f +- %.3f (n=%d); leader %.3f trailer %.3f'%(np.nanmean(diff),np.nanstd(diff)/len(diff)**.5,len(diff),np.nanmean(ld[m.values]),np.nanmean(tr[m.values])))
# by lead size
for k in (1,2):
    mk=(d.hd.abs()==k).values;dd=(tr-ld)[mk];print('   lead %d: trailer-leader %+.3f +- %.3f n=%d'%(k,dd.mean(),dd.std()/len(dd)**.5,len(dd)))
# G5
print('G5 level at HT -> FT draw')
for g in (0,1,2):
    s=d[(d.HTHG==g)&(d.HTAG==g)];print(' %d-%d n=%d draw %.3f; home win %.3f'%(g,g,len(s),(s.res==0).mean(),(s.res==1).mean()))
