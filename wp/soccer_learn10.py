"""Soccer learn-the-game #10: how right is the CLOSE by price bucket (favourite-longshot, not-lose), does close beat open, O/U 2.5, season start/end (fd_full 2019-07+, train <2023-07, test 2023-07+; bootstrap over matches)
Guesses written BEFORE running:
G1 Close 1X2 is calibrated within 1.5 pts in every price bucket (home/draw/away pooled), incl. heavy favourites >=0.75 and longshots <0.10 on test.
G2 Not-lose for the favourite (fav win + draw) at 0.85-0.95 buckets is calibrated within 1 pt (Jacob's short-priced structure).
G3 Close beats the opening (Avg open) in log loss by >=0.001 on test (information arrives before kickoff).
G4 Over/under 2.5 close: over rate within 2 pts of implied in every bucket, and per-division resid within 2 pts.
G5 A power (favourite-longshot) correction p^k fit on train adds <0.0005 ll on test.
G6 First 5 team-games of a season: home-win resid within 1.5 pts; last 3 team-games: draw resid within 1.5 pts.
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
rng=np.random.default_rng(10)
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False)
d['Date']=pd.to_datetime(d['Date'],dayfirst=True,errors='coerce')
d=d.dropna(subset=['Date','FTR','FTHG','FTAG']).sort_values('Date').reset_index(drop=True)
def dv(h,dr,a):
    p=np.stack([1/h,1/dr,1/a],1); return p/p.sum(1,keepdims=True)
m=d[['AvgCH','AvgCD','AvgCA','AvgH','AvgD','AvgA']].notna().all(1)&(d.Date>='2019-07-01')
s=d[m].copy().reset_index(drop=True)
P=dv(s.AvgCH.values,s.AvgCD.values,s.AvgCA.values); Po=dv(s.AvgH.values,s.AvgD.values,s.AvgA.values)
y=s.FTR.map({'H':0,'D':1,'A':2}).astype(int).values
t=(s.Date>='2023-07-01').values
print("rows",len(s),"train",(~t).sum(),"test",t.sum())
def ci(x,B=1500):
    x=np.asarray(x,float);n=len(x);mm=[x[rng.integers(0,n,n)].mean() for _ in range(B)];return x.mean(),np.percentile(mm,2.5),np.percentile(mm,97.5)
def ll(P,y): return -np.log(np.clip(P[np.arange(len(y)),y],1e-9,1))
# G1 buckets pooled over 3 outcomes
for nm,msk in [('all',np.ones(len(s),bool)),('test',t)]:
    print("G1",nm)
    for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.75),(.75,1)]:
        said=[];hit=[]
        for k in range(3):
            q=msk&(P[:,k]>=lo)&(P[:,k]<hi); said+=list(P[q,k]); hit+=list((y[q]==k).astype(float))
        said=np.array(said);hit=np.array(hit)
        if len(said)<30: continue
        r=hit-said; mu,l,h=ci(r,600)
        print("  %.2f-%.2f n=%d said %.3f hit %.3f resid %+.3f [%+.3f,%+.3f]"%(lo,hi,len(said),said.mean(),hit.mean(),mu,l,h))
# G2 favourite not-lose
fav=np.where(P[:,0]>=P[:,2],0,2)
nl=np.array([P[i,fav[i]]+P[i,1] for i in range(len(s))]); got=np.array([(y[i]==fav[i]) or (y[i]==1) for i in range(len(s))]).astype(float)
win=np.array([P[i,fav[i]] for i in range(len(s))]); gw=(y==fav).astype(float)
print("G2 favourite not-lose (all / test)")
for lo,hi in [(.7,.8),(.8,.85),(.85,.9),(.9,.95),(.95,1)]:
    for nm,msk in [('all',np.ones(len(s),bool)),('test',t)]:
        q=msk&(nl>=lo)&(nl<hi)
        if q.sum()<30: continue
        mu,l,h=ci(got[q]-nl[q],600); print("  %s %.2f-%.2f n=%d said %.3f hit %.3f resid %+.3f [%+.3f,%+.3f]"%(nm,lo,hi,q.sum(),nl[q].mean(),got[q].mean(),mu,l,h))
# G3 close vs open
g=ll(Po[t],y[t])-ll(P[t],y[t]); print("G3 open-close ll test %.5f [%.5f,%.5f] (open ll %.4f close %.4f)"%(*ci(g),ll(Po[t],y[t]).mean(),ll(P[t],y[t]).mean()))
# G3b move direction: does home-prob move after open predict residual vs close? (close already includes it)
mv=P[:,0]-Po[:,0]; hr=(y==0)-P[:,0]
print("   resid of close vs home move slope (test): %.3f"%np.polyfit(mv[t],hr[t],1)[0])
# G4 O/U 2.5
o=s[['AvgC>2.5','AvgC<2.5']].notna().all(1).values
po=(1/s['AvgC>2.5'])/(1/s['AvgC>2.5']+1/s['AvgC<2.5']); ov=((s.FTHG+s.FTAG)>2.5).astype(float)
print("G4 O/U 2.5 n=%d"%o.sum())
for lo,hi in [(.3,.4),(.4,.45),(.45,.5),(.5,.55),(.55,.6),(.6,.7),(.7,.9)]:
    q=o&(po>=lo)&(po<hi)
    if q.sum()<30: continue
    mu,l,h=ci((ov-po)[q],600); print("  over said %.2f-%.2f n=%d said %.3f hit %.3f resid %+.3f [%+.3f,%+.3f]"%(lo,hi,q.sum(),po[q].mean(),ov[q].mean(),mu,l,h))
s['ou_r']=ov-po
x=s[o].groupby('Div').ou_r.agg(['mean','count']).query('count>600'); print("  by Div resid:",x['mean'].round(3).to_dict())
tt=o&t; print("  test overall resid %+.3f [%+.3f,%+.3f]"%ci((ov-po)[tt]))
# G5 power correction p^k renormalised
def pw(P,k): z=P**k; return z/z.sum(1,keepdims=True)
ks=np.linspace(0.9,1.1,41); kb=ks[np.argmin([ll(pw(P[~t],k),y[~t]).mean() for k in ks])]
g=ll(P[t],y[t])-ll(pw(P[t],kb),y[t]); print("G5 power k(train)=%.3f test ll gain %.5f [%.5f,%.5f]"%(kb,*ci(g)))
# G6 season start/end
d2=pd.concat([s[['Div','season','Date','HomeTeam']].rename(columns={'HomeTeam':'T'}).assign(i=s.index),s[['Div','season','Date','AwayTeam']].rename(columns={'AwayTeam':'T'}).assign(i=s.index)])
d2=d2.sort_values(['Div','season','T','Date']); d2['n']=d2.groupby(['Div','season','T']).cumcount(); d2['N']=d2.groupby(['Div','season','T']).T.transform('size')
d2['fromend']=d2.N-1-d2.n
first=d2[d2.n<5].groupby('i').size().reindex(s.index).fillna(0)>0
last=d2[d2.fromend<3].groupby('i').size().reindex(s.index).fillna(0)>0
hrs=(y==0)-P[:,0]; drs=(y==1)-P[:,1]
for nm,q in [('first5 any team',first.values),('last3 any team',last.values)]:
    print("G6",nm,"n=%d"%q.sum(),"home resid %+.3f [%+.3f,%+.3f]"%ci(hrs[q]),"draw resid %+.3f [%+.3f,%+.3f]"%ci(drs[q]),"| test home %+.3f draw %+.3f"%(hrs[q&t].mean(),drs[q&t].mean()))
