"""Cycle 16 soccer learn-the-game #4 (closing odds 2012-2026, test = 2023-07+). Guesses written BEFORE running:
G1 Recent form residual (mean of last 5 results' actual points minus market-expected points) does NOT predict the next match's residual (|slope|<0.05 pts per pt, OOT): the market already prices form.
G2 Recent shots-on-target share (last 5, own SOT/(own+opp)) minus market expectation: also nothing (|corr with next residual|<0.03); SOT share is a better signal than results but still priced.
G3 Favourites (devig pW>=0.80): win by 2+ goals ~55% of ALL games, clean sheet ~45%, and the fav loses <=4%.
G4 A team that lost by 3+ last match is no different next match vs market (|resid|<0.05 pts, n large), no bounce-back and no hangover.
G5 Matches with a red card (HR+AR>0): the carded side's goal diff is about -0.9 vs market-expected margin (a red = ~ -0.9 goals over the whole match on average).
"""
import pandas as pd,numpy as np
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
d=d.dropna(subset=['pH']).sort_values('Date').reset_index(drop=True)
d['oot']=d.Date>='2023-07-01'
for c in ['HST','AST','HR','AR']: d[c]=pd.to_numeric(d[c],errors='coerce')
# long format
rows=[]
for i,r in d.iterrows():
    for side in ('H','A'):
        h=side=='H'
        gf,ga=(r.FTHG,r.FTAG) if h else (r.FTAG,r.FTHG)
        pw,pl=(r.pH,r.pA) if h else (r.pA,r.pH)
        pts=3*(gf>ga)+(gf==ga); ex=3*pw+r.pD
        sot=(r.HST,r.AST) if h else (r.AST,r.HST)
        rows.append((r.Div,r.HomeTeam if h else r.AwayTeam,r.Date,i,gf,ga,pts,ex,sot[0],sot[1],r.oot))
L=pd.DataFrame(rows,columns=['div','team','date','mi','gf','ga','pts','ex','sf','sa','oot']).sort_values(['div','team','date'])
L['res']=L.pts-L.ex
g=L.groupby(['div','team'])
L['form5']=g.res.transform(lambda s:s.shift(1).rolling(5,min_periods=5).mean())
L['ssh']=(L.sf/(L.sf+L.sa))
L['sot5']=g.ssh.transform(lambda s:s.shift(1).rolling(5,min_periods=5).mean())
L['lastlose3']=g.apply(lambda x:((x.ga-x.gf)>=3).shift(1)).reset_index(level=[0,1],drop=True)
L['lastmargin']=g.apply(lambda x:(x.gf-x.ga).shift(1)).reset_index(level=[0,1],drop=True)
def slope(x,y):
    m=x.notna()&y.notna();x=x[m];y=y[m];b=np.cov(x,y)[0,1]/x.var();n=len(x);r=y-b*x-(y.mean()-b*x.mean())
    se=(r.var()/(n*x.var()))**.5;return b,se,n,np.corrcoef(x,y)[0,1]
print('G1 form residual -> next residual (slope, se, n, corr)')
for nm,s in [('all',L),('train',L[~L.oot]),('test',L[L.oot])]: print(' ',nm,'%.3f +/- %.3f n=%d r=%.3f'%slope(s.form5,s.res))
print('G2 SOT share last5 (minus 0.5) -> next residual; partial on form5 via both')
L2=L.dropna(subset=['sot5','form5']).copy();L2['sx']=L2.sot5-0.5
for nm,s in [('all',L2),('train',L2[~L2.oot]),('test',L2[L2.oot])]:
    print(' ',nm,'sot %.3f +/- %.3f n=%d r=%.3f'%slope(s.sx,s.res))
X=np.c_[np.ones(len(L2)),L2.sx,L2.form5];
tr=~L2.oot.values
b=np.linalg.lstsq(X[tr],L2.res.values[tr],rcond=None)[0];pred=X@b
te=L2.oot.values;mse0=((L2.res.values[te])**2).mean();mse1=((L2.res.values[te]-pred[te])**2).mean()
print('  joint fit train coefs',b.round(3),'test MSE %.4f -> %.4f (n=%d)'%(mse0,mse1,te.sum()))
print('G3 favourites pW>=0.80')
m=d[(d.pH>=0.8)|(d.pA>=0.8)].copy();hf=m.pH>=0.8
gd=np.where(hf,m.FTHG-m.FTAG,m.FTAG-m.FTHG);ga=np.where(hf,m.FTAG,m.FTHG)
for nm,k in [('all',np.ones(len(m),bool)),('train',~m.oot.values),('test',m.oot.values)]:
    n=k.sum();print(' ',nm,'n',n,'win2+ %.3f clean %.3f lose %.3f win %.3f'%((gd[k]>=2).mean(),(ga[k]==0).mean(),(gd[k]<0).mean(),(gd[k]>0).mean()))
print('G4 after a 3+ loss: next residual')
a=L[L.lastlose3==True]
for nm,s in [('all',a),('train',a[~a.oot]),('test',a[a.oot])]: print(' ',nm,'n',len(s),'mean res %.3f +/- %.3f'%(s.res.mean(),s.res.std()/len(s)**.5))
print('G5 red cards (final totals only)')
d['exm']=(d.pH-d.pA)  # rough
d['gd']=d.FTHG-d.FTAG
# expected margin via regression of gd on (pH-pA) among no-red games
nr=d[(d.HR==0)&(d.AR==0)]
k=np.polyfit(nr.pH-nr.pA,nr.gd,1);d['egd']=np.polyval(k,d.pH-d.pA);d['rd']=d.gd-d.egd
for nm,mask in [('home red only',(d.HR>0)&(d.AR==0)),('away red only',(d.AR>0)&(d.HR==0)),('both',(d.HR>0)&(d.AR>0))]:
    s=d[mask];print(' ',nm,'n',len(s),'gd resid %.3f +/- %.3f'%(s.rd.mean(),s.rd.std()/len(s)**.5))
print('  share of games with a red %.3f'%(((d.HR>0)|(d.AR>0)).mean()))
