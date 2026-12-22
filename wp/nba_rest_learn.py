"""NBA rest / back-to-back learn-the-game test. Data: sportsdataverse espn_nba_team_boxscores (dir arg). seasons keyed by end year.
GUESSES written BEFORE running:
1. Team on 2nd night of a back-to-back (played yesterday, opp did not) loses ~1.5 pts of margin vs rating-expected.
2. B2B hurts more on the road than at home (road B2B <= -2, home B2B ~ -1).
3. Both teams on B2B = no effect on the margin (cancels) ; 3 games in 4 nights adds ~-0.5 more.
4. Long rest (3+ days) vs 1 day off: ~0 (rust cancels rest).
5. Home court margin 2025-26+ ~ +2.5 pts (down from ~3 pre-2020 era).
6. Adding rest flags improves out-of-time margin MSE by >0.05 pts^2 (CI > 0).
Train seasons 2022-2025 (through 2024-25), test 2026-2027 (2025-26 + 2026-27). Rating = pre-game shrunk avg margin (prior .7*last season avg, k=10)."""
import sys,numpy as np,pandas as pd
D=sys.argv[1]
T=pd.concat([pd.read_parquet(f"{D}/team_box_{y}.parquet") for y in range(2022,2028)])
T=T[T.season_type==2].drop_duplicates(['game_id','team_id']).copy();T['game_date']=pd.to_datetime(T.game_date).dt.normalize()
T['margin']=T.team_score-T.opponent_team_score;T=T.sort_values(['game_date','game_id'])
# last season avg margin
sa=T.groupby(['season','team_id']).margin.mean().reset_index();sa['season']+=1;sa=sa.rename(columns={'margin':'prior'})
T=T.merge(sa,on=['season','team_id'],how='left');T['prior']=T.prior.fillna(0)
K=10
rows=[]
for (s,t),g in T.groupby(['season','team_id']):
    g=g.sort_values('game_date');cum=0;n=0;prev=None;dates=[]
    for _,r in g.iterrows():
        rating=(.7*r.prior*K+cum)/(K+n)
        d=r.game_date;rest=(d-prev).days if prev is not None else 7
        n4=sum(1 for x in dates if (d-x).days<=3);n6=sum(1 for x in dates if (d-x).days<=5)
        rows.append((r.game_id,r.season,t,r.team_home_away,r.margin,rating,rest,n4,n6,n,d))
        cum+=r.margin;n+=1;prev=d;dates.append(d)
R=pd.DataFrame(rows,columns=['gid','season','team','ha','margin','rating','rest','n4','n6','gp','date'])
H=R[R.ha=='home'].set_index('gid');A=R[R.ha=='away'].set_index('gid')
G=H.join(A,lsuffix='_h',rsuffix='_a',how='inner');G=G[(G.gp_h>=8)&(G.gp_a>=8)]
G['y']=G.margin_h
G['rd']=G.rating_h-G.rating_a
G['b2b_h']=(G.rest_h==1).astype(int);G['b2b_a']=(G.rest_a==1).astype(int)
G['lr_h']=(G.rest_h>=4).astype(int);G['lr_a']=(G.rest_a>=4).astype(int)
G['t34_h']=(G.n4_h>=2).astype(int);G['t34_a']=(G.n4_a>=2).astype(int)
G['both_b2b']=G.b2b_h*G.b2b_a
tr=G[G.season_h<=2025];te=G[G.season_h>=2026]
def ols(d,cols):
    X=np.column_stack([np.ones(len(d))]+[d[c] for c in cols]);b,*_=np.linalg.lstsq(X,d.y.values,rcond=None)
    res=d.y.values-X@b;cov=np.linalg.inv(X.T@X)*res.var(ddof=len(b));return b,np.sqrt(np.diag(cov))
cols=['rd','b2b_h','b2b_a','lr_h','lr_a','t34_h','t34_a','both_b2b']
for nm,d in [('train 22-25',tr),('test 26-27',te),('all',G)]:
    b,se=ols(d,cols);print(nm,'n',len(d));print('  hca %.2f+/-%.2f'%(b[0],se[0]))
    for c,bb,ss in zip(cols,b[1:],se[1:]):print('  %-9s %+.2f +/-%.2f'%(c,bb,ss))
base=['rd'];b0,_=ols(tr,base);b1,_=ols(tr,cols)
def pred(d,b,c):return b[0]+sum(bb*d[x].values for bb,x in zip(b[1:],c))
e0=(te.y-pred(te,b0,base))**2;e1=(te.y-pred(te,b1,cols))**2;dd=(e0-e1).values
bs=[np.random.default_rng(i).choice(dd,len(dd)).mean() for i in range(2000)]
print('OOT MSE gain (base-flags) %.3f CI %.3f..%.3f  base rmse %.2f'%(dd.mean(),*np.percentile(bs,[2.5,97.5]),np.sqrt(e0.mean())))
# raw splits (residual vs rating-only model)
te=te.assign(res=te.y-pred(te,b0,base));tr=tr.assign(res=tr.y-pred(tr,b0,base))
def split(d,m,nm):
    x=d[m].res;print('  %-26s n=%4d resid %+.2f +/-%.2f'%(nm,len(x),x.mean(),x.std()/np.sqrt(max(len(x),1))))
for nm,d in [('train',tr),('test',te)]:
    print(nm)
    split(d,(d.b2b_h==1)&(d.b2b_a==0),'home B2B only');split(d,(d.b2b_a==1)&(d.b2b_h==0),'away B2B only (resid is home margin)')
    split(d,(d.b2b_a==1)&(d.b2b_h==1),'both B2B');split(d,(d.b2b_h==0)&(d.b2b_a==0),'neither B2B')
    split(d,(d.lr_h==1)&(d.rest_a<=2),'home 4+ rest vs <=2');split(d,(d.lr_a==1)&(d.rest_h<=2),'away 4+ rest vs <=2')
# home win rate and hca by season, win-prob calibration of sigma
print('home win rate / mean home margin by season:')
for s,d in G.groupby('season_h'):print(' ',s,len(d),'%.3f'%(d.y>0).mean(),'%.2f'%d.y.mean())
# --- single pooled B2B diff feature, OOT
G['db']=G.b2b_h-G.b2b_a;tr=G[G.season_h<=2025];te=G[G.season_h>=2026]
for nm,d in [('train',tr),('test',te)]:
    b,se=ols(d,['rd','db']);print('pooled db',nm,'coef %+.2f +/-%.2f'%(b[2],se[2]))
bA,_=ols(tr,['rd']);bB,_=ols(tr,['rd','db'])
eA=(te.y-pred(te,bA,['rd']))**2;eB=(te.y-pred(te,bB,['rd','db']))**2;dd=(eA-eB).values
bs=[np.random.default_rng(i).choice(dd,len(dd)).mean() for i in range(2000)]
print('pooled B2B OOT MSE gain %.3f CI %.3f..%.3f'%(dd.mean(),*np.percentile(bs,[2.5,97.5])))
# win-prob log loss with normal sigma
from math import erf
sg=np.sqrt(((tr.y-pred(tr,bB,['rd','db']))**2).mean())
def ll(d,b,c):
    from scipy.stats import norm
    p=norm.cdf(pred(d,b,c)/sg);w=(d.y>0).astype(float).values;return -(w*np.log(p)+(1-w)*np.log(1-p))
l=ll(te,bA,['rd'])-ll(te,bB,['rd','db']);bs=[np.random.default_rng(i).choice(l,len(l)).mean() for i in range(2000)]
print('pooled B2B OOT logloss gain %.4f CI %.4f..%.4f'%(l.mean(),*np.percentile(bs,[2.5,97.5])))
print('rmse train %.2f'%sg)
