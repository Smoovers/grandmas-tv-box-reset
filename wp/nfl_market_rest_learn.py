"""NFL learn-the-game #8: home field, rest/bye, weather, kickers, divisional dogs, and how well the closing moneyline/spread is calibrated (nflverse games.csv + pbp 2016-2026 REG; train 2016-22, test 2023-26; bootstrap by game). Arg: dir with games.csv, pbp<year>.csv.gz.
Guesses written BEFORE running:
1. Home win rate 2023+ ~53% (pre-2020 ~57%); home margin ~+1.3 pts, shrinking over the decade.
2. De-vigged closing moneyline is calibrated within 3 pts in every bucket (<35,35-50,50-65,65-80,80+) over 2016-26.
3. A logistic fit on closing spread (train 2016-22) does NOT beat the de-vigged ML on 2023-26 log loss (market already efficient; gain < 0.002).
4. Short-rest team (rest<=5 vs opponent >=7): margin minus spread within +-1.5 pts (market prices it).
5. Bye team (rest>=13 vs opp <=8): ATS cover rate 50% +-3.
6. Cold/wind (temp<=25 or wind>=15, outdoor): actual total minus closing total within +-1.5 of the all-game average (market adjusts weather).
7. FG% by distance: 30-39 90%, 40-49 83%, 50+ 66%; all up since 2020.
8. Divisional underdogs cover >=51%.
Benchmark: the market itself (ML devig, spread line)."""
import sys,glob,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(1);d=sys.argv[1]
g=pd.read_csv(d+'/games.csv');g=g[(g.game_type=='REG')&g.result.notna()&g.spread_line.notna()&(g.season>=2016)].copy()
g['hm']=g.result;g['hw']=(g.result>0).astype(float);g.loc[g.result==0,'hw']=.5
def ci(x,gid=None,n=2000):
    x=np.asarray(x,float);b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)];return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
print('G1 home win% / margin by season')
for s,a in g.groupby('season'):print(f' {s}: win {a.hw.mean()*100:.1f}% margin {a.hm.mean():+.2f} spread {a.spread_line.mean():+.2f} n={len(a)}')
a=g[g.season>=2023];print(' 2023+ win',round(a.hw.mean()*100,1),'margin',round(a.hm.mean(),2))
h=g.dropna(subset=['home_moneyline','away_moneyline']).copy();h=h[(h.home_moneyline.abs()>=100)&(h.away_moneyline.abs()>=100)]
def imp(m):return np.where(m<0,-m/(-m+100),100/(m+100))
ph=imp(h.home_moneyline.values);pa=imp(h.away_moneyline.values);h['p']=ph/(ph+pa)
print('G2 ML devig calibration, all 2016-26 (bucket: said / hit / n)')
for lo,hi in [(0,.35),(.35,.5),(.5,.65),(.65,.8),(.8,1.01)]:
    b=h[(h.p>=lo)&(h.p<hi)];print(f' {lo}-{hi}: {b.p.mean()*100:.1f} / {b.hw.mean()*100:.1f} n={len(b)}')
tr=h[h.season<=2022];te=h[h.season>=2023]
def ll(p,y):p=np.clip(p,1e-6,1-1e-6);return -(y*np.log(p)+(1-y)*np.log(1-p))
m=LogisticRegression(C=100).fit(tr[['spread_line']],(tr.hm>0).astype(int))
ps=m.predict_proba(te[['spread_line']])[:,1];y=(te.hm>0).astype(float).values
l_ml=ll(te.p.values,y);l_sp=ll(ps,y)
print('G3 test 2023+ n=',len(te),'ll ML',l_ml.mean().round(4),'spread-logit',l_sp.mean().round(4),'ML minus spread (neg=ML better) %.4f [%.4f,%.4f]'%ci(l_ml-l_sp))
print(' each spread point ~',round(m.coef_[0][0]*25,1),'pct pts near pick-em (logit slope %.3f)'%m.coef_[0][0])
g['ats']=g.hm-g.spread_line   # home margin minus spread (positive spread favours home)
def ats(name,a):
    a=a[a.hm!=a.spread_line]; 
    print(f' {name}: n={len(a)} margin-spread {a.ats.mean():+.2f}  home covers {(a.ats>0).mean()*100:.1f}%')
print('G4 rest')
b=g[(g.home_rest-g.away_rest<=-2)];print(f' home has >=2 fewer rest days: n={len(b)} margin-spread {b.ats.mean():+.2f} home covers {(b.ats>0).mean()*100:.1f}%')
b=g[(g.home_rest-g.away_rest>=2)];print(f' home has >=2 more rest days: n={len(b)} margin-spread {b.ats.mean():+.2f} home covers {(b.ats>0).mean()*100:.1f}%')
print('G5 bye')
b=g[(g.home_rest>=13)&(g.away_rest<=8)];print(f' home off bye: n={len(b)} ATS home {(b.ats>0).mean()*100:.1f}% ats {b.ats.mean():+.2f}')
b=g[(g.away_rest>=13)&(g.home_rest<=8)];print(f' away off bye: n={len(b)} ATS away {(b.ats<0).mean()*100:.1f}% ats(home) {b.ats.mean():+.2f}')
print('G6 weather: actual total minus closing total')
g['tg']=g.total-g.total_line;o=g[~g.roof.isin(['dome','closed'])]
print(' all',round(g.tg.mean(),2),'outdoor',round(o.tg.mean(),2))
for nm,a in [('wind>=15',o[o.wind>=15]),('temp<=25',o[o.temp<=25]),('wind<10&temp>=50',o[(o.wind<10)&(o.temp>=50)]),('dome/closed',g[g.roof.isin(['dome','closed'])])]:
    print(f' {nm}: n={len(a)} actual-total {a.tg.mean():+.2f} (se {a.tg.std()/np.sqrt(len(a)):.2f}) mean closing total {a.total_line.mean():.1f}')
print('G8 divisional dogs: dog covers (push excl)')
dv=g[(g.div_game==1)&(g.spread_line!=0)&(g.hm!=g.spread_line)].copy();dv['dogc']=np.where(dv.spread_line>0,dv.ats<0,dv.ats>0)
nd=g[(g.div_game==0)&(g.spread_line!=0)&(g.hm!=g.spread_line)].copy();nd['dogc']=np.where(nd.spread_line>0,nd.ats<0,nd.ats>0)
print(f' div n={len(dv)} dog covers {dv.dogc.mean()*100:.1f}%  non-div {nd.dogc.mean()*100:.1f}%  div 2023+ {dv[dv.season>=2023].dogc.mean()*100:.1f}% n={(dv.season>=2023).sum()}')
cols=['season','season_type','play_type','field_goal_attempt','field_goal_result','kick_distance']
p=pd.concat([pd.read_csv(f,compression='gzip',usecols=cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp*.csv.gz'))]);p=p[(p.season_type=='REG')&(p.play_type=='field_goal')&p.field_goal_result.notna()].copy()
p['y']=(p.field_goal_result=='made').astype(int)
print('G7 FG% by distance (all / 2016-19 / 2020-22 / 2023+)')
for lo,hi in [(18,29),(30,39),(40,49),(50,70)]:
    a=p[(p.kick_distance>=lo)&(p.kick_distance<=hi)]
    print(f' {lo}-{hi}: {a.y.mean()*100:.1f}% n={len(a)} | '+' / '.join(f'{a[(a.season>=x)&(a.season<=z)].y.mean()*100:.1f}' for x,z in [(2016,2019),(2020,2022),(2023,2026)]))
