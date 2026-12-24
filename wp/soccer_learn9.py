"""Soccer learn-the-game #9: does the CLOSING price already know recent form and shot quality? (fd_full, 2019-07+ with Avg closing 1X2; train < 2023-07, test 2023-07+; bootstrap over matches)
Guesses written BEFORE running:
G1 Last-10 points-per-game difference (home minus away) has |resid slope| < 0.01 on home-win residual vs the close (market knows form), test ll gain from adding it < 0.0005.
G2 Last-10 shots-on-target difference (SoT for minus against, home minus away) adds < 0.001 log loss beyond the close on test (CI spans 0).
G3 Shot conversion (goals/SoT) does not persist: team-level corr between a team's previous-10 and next-10 conversion < 0.10 (luck).
G4 Home teams get fewer yellow cards than away by >= 0.15/game; and draw rate by closing-total bucket matches the close within 1.5 pts (low-total games draw more but the close knows).
G5 Teams whose last-10 goal diff is far above what their SoT diff predicts (lucky) do NOT underperform the close next game (|resid| < 1.5 pts).
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
rng=np.random.default_rng(9)
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False)
d['Date']=pd.to_datetime(d['Date'],dayfirst=True,errors='coerce')
d=d.dropna(subset=['Date','FTR','FTHG','FTAG']).sort_values('Date').reset_index(drop=True)
d['gid']=d.index
# long form
H=d[['gid','Date','HomeTeam','FTHG','FTAG','HST','AST','HY','AY','FTR']].rename(columns={'HomeTeam':'T','FTHG':'gf','FTAG':'ga','HST':'sf','AST':'sa','HY':'yf','AY':'ya'});H['pts']=H.FTR.map({'H':3,'D':1,'A':0});H['side']='h'
A=d[['gid','Date','AwayTeam','FTAG','FTHG','AST','HST','AY','HY','FTR']].rename(columns={'AwayTeam':'T','FTAG':'gf','FTHG':'ga','AST':'sf','HST':'sa','AY':'yf','HY':'ya'});A['pts']=A.FTR.map({'H':0,'D':1,'A':3});A['side']='a'
L=pd.concat([H,A]).sort_values(['T','Date','gid']).reset_index(drop=True)
L['sd']=L.sf-L.sa; L['gd']=L.gf-L.ga
g=L.groupby('T')
for c in ['pts','sd','gd','gf','sf']:
    L['p10_'+c]=g[c].transform(lambda x:x.shift(1).rolling(10,min_periods=8).mean())
L['p10_conv']=g['gf'].transform(lambda x:x.shift(1).rolling(10,min_periods=8).sum())/g['sf'].transform(lambda x:x.shift(1).rolling(10,min_periods=8).sum())
L['n10_conv']=g['gf'].transform(lambda x:x[::-1].shift(1).rolling(10,min_periods=8).sum()[::-1])/g['sf'].transform(lambda x:x[::-1].shift(1).rolling(10,min_periods=8).sum()[::-1])
for side,pre in [('h','h_'),('a','a_')]:
    q=L[L.side==side].set_index('gid')
    for c in ['p10_pts','p10_sd','p10_gd','p10_conv','p10_sf']: d[pre+c]=q[c]
def dv(h,dr,a):
    p=np.stack([1/h,1/dr,1/a],1); return p/p.sum(1,keepdims=True)
m=d[['AvgCH','AvgCD','AvgCA','h_p10_pts','a_p10_pts','h_p10_sd','a_p10_sd']].notna().all(1)&(d.Date>='2019-07-01')
s=d[m].copy(); p=dv(s.AvgCH.values,s.AvgCD.values,s.AvgCA.values)
y=s.FTR.map({'H':0,'D':1,'A':2}).astype(int).values
s['ph'],s['pd'],s['pa']=p.T; s['y']=y
s['dpts']=s.h_p10_pts-s.a_p10_pts; s['dsd']=s.h_p10_sd-s.a_p10_sd
s['lucky_h']=(s.h_p10_gd-0.3*s.h_p10_sd); s['lucky_a']=(s.a_p10_gd-0.3*s.a_p10_sd)  # goal diff above what 0.3*SoT diff predicts
s['dluck']=s.lucky_h-s.lucky_a
t=(s.Date>='2023-07-01').values
print("rows",len(s),"train",(~t).sum(),"test",t.sum())
def ci(x,B=2000):
    x=np.asarray(x,float);n=len(x);mm=[x[rng.integers(0,n,n)].mean() for _ in range(B)];return x.mean(),np.percentile(mm,2.5),np.percentile(mm,97.5)
def ll(P,y): return -np.log(np.clip(P[np.arange(len(y)),y],1e-9,1))
def adj(P,x,b):
    z=np.log(P).copy(); z[:,0]+=b*x; z[:,2]-=b*x; e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def fit_b(P,x,y):
    bs=np.linspace(-0.3,0.3,121); return bs[np.argmin([ll(adj(P,x,b),y).mean() for b in bs])]
P=np.stack([s.ph,s['pd'],s.pa],1)
for nm,col in [('G1 form (ppg diff)','dpts'),('G2 SoT diff','dsd'),('G5 luck (gd - .3*SoTd)','dluck')]:
    x=s[col].values; b=fit_b(P[~t],x[~t],y[~t])
    gain=ll(P[t],y[t])-ll(adj(P[t],x[t],b),y[t])
    hr=(y[t]==0)-P[t][:,0]
    sl=np.polyfit(x[t],hr,1)[0]
    # game bootstrap of slope
    idx=np.where(t)[0]; sls=[]
    for _ in range(500):
        k=rng.integers(0,len(idx),len(idx)); sls.append(np.polyfit(x[idx][k],hr[k],1)[0])
    print(nm,"b(train)=%.3f"%b,"test ll gain %.5f [%.5f,%.5f]"%ci(gain),"home-win resid slope %.4f [%.4f,%.4f]"%(sl,*np.percentile(sls,[2.5,97.5])))
    # tercile of x
    q=pd.qcut(x[t],3,labels=False)
    print("   resid home-win by tercile of x:",[ "%.3f"%hr[q==i].mean() for i in range(3)])
# G3 conversion persistence
c=d.dropna(subset=['h_p10_conv']).copy()
Lc=L.dropna(subset=['p10_conv','n10_conv']); Lc=Lc[np.isfinite(Lc.p10_conv)&np.isfinite(Lc.n10_conv)]
Lc=Lc.groupby('T').apply(lambda z:z.iloc[::10]).reset_index(drop=True)  # non-overlapping windows
r=np.corrcoef(Lc.p10_conv,Lc.n10_conv)[0,1]
bs=[np.corrcoef(*[Lc[['p10_conv','n10_conv']].values[k].T for k in [rng.integers(0,len(Lc),len(Lc))]])[0,1] for _ in range(500)]
print("G3 conversion persistence r=%.3f [%.3f,%.3f] n=%d"%(r,*np.percentile(bs,[2.5,97.5]),len(Lc)))
# G4 yellows & draw by close total
yy=d.dropna(subset=['HY','AY']); print("G4 yellows home %.3f away %.3f diff %.3f [%.3f,%.3f]"%((yy.HY.mean(),yy.AY.mean())+ci(yy.HY-yy.AY)))
yy=yy[yy.Date>='2023-07-01']; print("   test: home %.3f away %.3f"%(yy.HY.mean(),yy.AY.mean()))
o=s[s['AvgC>2.5'].notna()].copy() if 'AvgC>2.5' in s else None
po=(1/o['AvgC>2.5'])/(1/o['AvgC>2.5']+1/o['AvgC<2.5']); o['po']=po
o['b']=pd.qcut(o.po,4,labels=False)
for i in range(4):
    q=o[o.b==i]; r=(q.y==1)*1.-q['pd']
    print("   total-bucket",i,"n",len(q),"P(over) said %.2f"%q.po.mean(),"draw %.3f said %.3f resid %.4f [%.4f,%.4f]"%((((q.y==1).mean()),q['pd'].mean())+ci(r)))
# grade by tercile of dluck, away too
print("== replication of low-total draw resid (bucket 0 = lowest P(over)) by era")
for nm,mk in [('train <2023-07',o.Date<'2023-07-01'),('test',o.Date>='2023-07-01')]:
    q=o[mk]; b0=q[q.po<=q.po.quantile(.25)] if False else q[q.po<0.44]
    r=(b0.y==1)*1.-b0['pd']; print(nm,len(b0),"draw %.3f said %.3f resid %.4f [%.4f,%.4f]"%(((b0.y==1).mean(),b0['pd'].mean())+ci(r)))
