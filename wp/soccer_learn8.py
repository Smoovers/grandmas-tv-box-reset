"""Soccer learn-the-game #8: rest days and the festive (Dec 26-Jan 2) fixture pile-up vs the CLOSING price.
Guesses written BEFORE running:
1. Raw: a team on <=3 days rest wins less than one on >=7 days (raw home win rate gap >=3 pts when home short-rest vs home long-rest). 
2. But the closing price already prices it: home-win residual (actual - devigged close) in each rest bucket within 1.5 pts of 0.
3. Festive period (Dec 26-Jan 2): total goals/game is >=0.15 above the rest of the Oct-Mar season, and the closing O/U 2.5 over price is within 2 pts of the over rate (market knows).
4. Festive draw rate within 1.5 pts of the closing draw price.
5. Rest difference (home rest minus away rest, capped +-7) adds <0.0005 log loss beyond the close (CI includes 0).
Data: fd_full (leagues in data only, rest = days since that team's previous league match in the file, cup/Europe games not seen -> noisy). Test = 2023-07+.
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
d=pd.read_csv('data/fd_full.csv.gz',low_memory=False)
d['Date']=pd.to_datetime(d['Date'],dayfirst=True,errors='coerce')
d=d.dropna(subset=['Date','FTR','FTHG','FTAG']).reset_index(drop=True)
rng=np.random.default_rng(8)
ev=pd.concat([d[['Date','HomeTeam']].rename(columns={'HomeTeam':'T'}).assign(i=d.index,s='h'),
              d[['Date','AwayTeam']].rename(columns={'AwayTeam':'T'}).assign(i=d.index,s='a')]).sort_values(['T','Date'])
ev['prev']=ev.groupby('T')['Date'].shift(1)
ev['rest']=(ev['Date']-ev['prev']).dt.days
d['hr']=ev[ev.s=='h'].set_index('i')['rest']; d['ar']=ev[ev.s=='a'].set_index('i')['rest']
def dv(h,dr,a):
    p=np.stack([1/h,1/dr,1/a],1); return p/p.sum(1,keepdims=True)
cols=['AvgCH','AvgCD','AvgCA']
m=d[cols].notna().all(1)&d.hr.notna()&d.ar.notna()&(d.hr<30)&(d.ar<30)&(d['Date']>='2019-07-01')
s=d[m].copy(); p=dv(s.AvgCH.values,s.AvgCD.values,s.AvgCA.values); y=s.FTR.map({'H':0,'D':1,'A':2}).astype(int).values
s['ph'],s['pd'],s['pa']=p.T; s['yh']=(y==0)*1.; s['yd']=(y==1)*1.; s['ya']=(y==2)*1.
t=(s['Date']>='2023-07-01').values
print("rows",len(s),"test",t.sum())
def ci(x,B=2000):
    x=np.asarray(x,float);n=len(x);mm=[x[rng.integers(0,n,n)].mean() for _ in range(B)]
    return x.mean(),np.percentile(mm,2.5),np.percentile(mm,97.5)
for nm,mk in [('all',np.ones(len(s),bool)),('test',t)]:
  print("==",nm)
  S=s[mk]
  for lab,sel in [('home rest<=3',S.hr<=3),('home rest 4-6',(S.hr>=4)&(S.hr<=6)),('home rest>=7',S.hr>=7),('away rest<=3',S.ar<=3),('away rest>=7',S.ar>=7)]:
    q=S[sel]; print(lab,len(q),"home win %.3f said %.3f resid %.4f [%.4f,%.4f]"%((q.yh.mean(),q.ph.mean())+ci(q.yh-q.ph)),
      "| away resid %.4f [%.4f,%.4f]"%ci(q.ya-q.pa))
  q=S[(S.hr<=3)&(S.ar>=7)]; print("G1 home short/away long",len(q),"home win %.3f said %.3f resid %.4f [%.4f,%.4f]"%((q.yh.mean(),q.ph.mean())+ci(q.yh-q.ph)))
  q=S[(S.hr>=7)&(S.ar<=3)]; print("home long/away short",len(q),"home win %.3f said %.3f resid %.4f [%.4f,%.4f]"%((q.yh.mean(),q.ph.mean())+ci(q.yh-q.ph)))
# festive
d['md']=d.Date.dt.month*100+d.Date.dt.day
d['fest']=((d.md>=1226)|(d.md<=102))
d['seas']=(d.md>=1001)|(d.md<=331)
d['tg']=d.FTHG+d.FTAG
print("== festive goals")
for nm,mk in [('2012-',d.seas),('test',d.seas&(d.Date>='2023-07-01'))]:
    a=d[mk&d.fest]; b=d[mk&~d.fest]
    print(nm,"festive n",len(a),"goals %.3f"%a.tg.mean(),"rest n",len(b),"%.3f"%b.tg.mean(),"diff %.3f [%.3f,%.3f]"%ci_diff(a.tg,b.tg) if False else "")
def bdiff(a,b,B=2000):
    a=np.asarray(a,float);b=np.asarray(b,float);r=[a[rng.integers(0,len(a),len(a))].mean()-b[rng.integers(0,len(b),len(b))].mean() for _ in range(B)]
    return a.mean()-b.mean(),np.percentile(r,2.5),np.percentile(r,97.5)
for nm,mk in [('all',d.seas),('test',d.seas&(d.Date>='2023-07-01'))]:
    a=d[mk&d.fest]; b=d[mk&~d.fest]
    print("G3 goals/game",nm,len(a),"%.3f vs %.3f"%(a.tg.mean(),b.tg.mean()),"diff %.3f [%.3f,%.3f]"%bdiff(a.tg,b.tg))
    for lab,sel in [('festive',a),('nonfest',b)]:
        x=sel[sel['Avg>2.5'].notna()&sel['Avg<2.5'].notna()&sel['AvgC>2.5'].notna()] if False else sel[sel['AvgC>2.5'].notna()&sel['AvgC<2.5'].notna()]
        po=(1/x['AvgC>2.5'])/(1/x['AvgC>2.5']+1/x['AvgC<2.5']); ov=(x.tg>2.5)*1.
        print("   O2.5",lab,len(x),"over %.3f said %.3f resid %.4f [%.4f,%.4f]"%((ov.mean(),po.mean())+ci(ov-po)))
# G4 festive draws & home wins from close
x=s[s['Date'].dt.month*100+s['Date'].dt.day>=1226].copy(); x2=s[s['Date'].dt.month*100+s['Date'].dt.day<=102]; x=pd.concat([x,x2])
for nm,mk in [('all',slice(None)),]:
    print("G4 festive",len(x),"draw %.3f said %.3f resid %.4f [%.4f,%.4f]"%((x.yd.mean(),x.pd.mean())+ci(x.yd-x.pd)),
          "| home resid %.4f [%.4f,%.4f]"%ci(x.yh-x.ph))
xt=x[x.Date>='2023-07-01']; print("   test",len(xt),"draw resid %.4f [%.4f,%.4f]"%ci(xt.yd-xt.pd))
# G5 rest diff adds? multinomial-ish: logit on home-win with close logit + restdiff, OOT
import statsmodels.api as sm
s['rd']=(s.hr.clip(2,8)-s.ar.clip(2,8))
lo=np.log(s.ph/(1-s.ph)); 
for k,nm in [('yh','H'),('ya','A')]:
    pp=s['p'+k[1]]; X=sm.add_constant(np.column_stack([np.log(pp/(1-pp)),s.rd]))
    r0=sm.Logit(s[k][~t],X[~t][:, :2]).fit(disp=0); r1=sm.Logit(s[k][~t],X[~t]).fit(disp=0)
    def llf(r,Xm,yy):
        q=np.clip(r.predict(Xm),1e-9,1-1e-9); return -(yy*np.log(q)+(1-yy)*np.log(1-q))
    yt=s[k][t].values
    dl=llf(r0,X[t][:, :2],yt)-llf(r1,X[t],yt)
    print("G5",nm,"rest-diff coef %.4f se %.4f | test ll gain %.5f [%.5f,%.5f]"%((r1.params.iloc[2],r1.bse.iloc[2])+ci(dl)))
