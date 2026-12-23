"""NFL learn-the-game #7: does the previous play (sack / penalty / big gain / turnover-free drive start) change the NEXT play beyond down-distance-field? + does the closing total lag scoring (nflverse pbp 2016-2026 REG; train 2016-22, test 2023-26; game-clustered bootstrap). Arg: dir with pbp<year>.csv.gz, games.csv.
Guesses written BEFORE running:
1. After a sack (same offense, next scrimmage play), next-play success (EPA>0) is lower than down/dist/field predicts (momentum). I guess WRONG-direction: it adds <0.001 log loss OOT (no momentum beyond the situation).
2. After an offensive penalty (false start/holding), same: nothing beyond situation (<0.001 gain).
3. After a 20+ yard play, next-play success is >=3 pts higher than the situation predicts (hot offense). I guess NOT: <1 pt.
4. Sack rate on 3rd&long (8+) is >=2x the sack rate on 1st down.
5. Closing total lags scoring: actual points minus closing total 2023-26 is within +-0.7 and shows no trend; the market adjusts within a season.
6. Closing spread: home actual margin minus spread averages ~0 (within 0.5) and favourites cover 50% (+-1.5).
7. Overtime ~6% of games; first-possession TD wins in OT >=0.
Benchmark: situation-only logistic (down, ydstogo, yardline, score diff, half secs) vs same + prev-play flags."""
import sys,glob,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(1)
d=sys.argv[1]
cols=['game_id','season','season_type','play_id','posteam','defteam','down','ydstogo','yardline_100','play_type','epa','success','sack','penalty','penalty_team','yards_gained','game_seconds_remaining','score_differential','qb_dropback','drive','fixed_drive','qtr','two_point_attempt','no_play']
df=pd.concat([pd.read_csv(f,compression='gzip',usecols=lambda c:c in cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp*.csv.gz'))])
df=df[(df.season_type=='REG')].sort_values(['game_id','play_id']).reset_index(drop=True)
# scrimmage plays: run/pass or sack or penalty no_play with down
sc=df[df.down.notna()&df.posteam.notna()&(df.two_point_attempt!=1)].copy()
sc['prev_same']=(sc.game_id==sc.game_id.shift(1))&(sc.posteam==sc.posteam.shift(1))&(sc.drive==sc.drive.shift(1))
sc['p_sack']=(sc.sack.shift(1)==1)&sc.prev_same
sc['p_pen']=((sc.penalty.shift(1)==1)&(sc.penalty_team.shift(1)==sc.posteam)&(sc.play_type.shift(1)=='no_play'))&sc.prev_same
sc['p_big']=((sc.yards_gained.shift(1)>=20)&(sc.play_type.shift(1).isin(['run','pass'])))&sc.prev_same
t=sc[sc.play_type.isin(['run','pass'])&sc.epa.notna()].copy()
t['y']=(t.epa>0).astype(int)
for c in ['p_sack','p_pen','p_big']:t[c]=t[c].astype(int)
t['sd']=t.score_differential.fillna(0).clip(-21,21);t['ss']=np.sqrt(t.game_seconds_remaining.clip(0,3600))
t['pass']=(t.play_type=='pass').astype(int)
def X(a,flags):
    base=[np.log(a.ydstogo.clip(1,30)),a.ydstogo.clip(1,30)/10,a.yardline_100/100,a.sd/10,a.ss/60]
    D=np.column_stack(base+[(a.down==k).astype(int) for k in (2,3,4)]+[a[c] for c in flags]);return D
tr=t[t.season<=2022];te=t[t.season>=2023]
def ll(p,y):p=np.clip(p,1e-6,1-1e-6);return -(y*np.log(p)+(1-y)*np.log(1-p))
print('G1-3 next-play success (EPA>0) after flag; n flagged test:')
base=LogisticRegression(max_iter=500,C=10).fit(X(tr,[]),tr.y);pb=base.predict_proba(X(te,[]))[:,1];lb=ll(pb,te.y.values)
games=te.game_id.values;ug,gi=np.unique(games,return_inverse=True)
for fl in ['p_sack','p_pen','p_big']:
    m=LogisticRegression(max_iter=500,C=10).fit(X(tr,[fl]),tr.y);pf=m.predict_proba(X(te,[fl]))[:,1];lf=ll(pf,te.y.values)
    diff=lb-lf
    gs=np.bincount(gi,weights=diff);n=np.bincount(gi)
    bs=[];
    for _ in range(1000):
        s=rng.integers(0,len(ug),len(ug));bs.append(gs[s].sum()/n[s].sum())
    sel=te[fl].values==1
    print(f' {fl}: flagged n={sel.sum()} (train {tr[fl].sum()}); actual succ {te.y.values[sel].mean()*100:.1f}% vs situation-only predicted {pb[sel].mean()*100:.1f}% ; gain ll {diff.mean():+.5f} CI {np.percentile(bs,2.5):+.5f}..{np.percentile(bs,97.5):+.5f}; coef {m.coef_[0][-1]:+.3f}')
# G4 sack rate by down/distance
dbk=sc[(sc.qb_dropback==1)]
print('G4 sack rate per dropback by situation:')
for nm,msk in [('1st',dbk.down==1),('2nd',dbk.down==2),('3rd&1-3',(dbk.down==3)&(dbk.ydstogo<=3)),('3rd&4-7',(dbk.down==3)&dbk.ydstogo.between(4,7)),('3rd&8+',(dbk.down==3)&(dbk.ydstogo>=8)),('4th',dbk.down==4)]:
    a=dbk[msk];print(f' {nm}: {a.sack.mean()*100:.1f}% n={len(a)}')
# game level
g=pd.read_csv(d+'/games.csv');g=g[(g.game_type=='REG')&g.home_score.notna()&g.total_line.notna()].copy()
g['pts']=g.home_score+g.away_score;g['err']=g.pts-g.total_line;g['mc']=g.result-g.spread_line
print('G5 actual total minus closing total by season (mean, se):')
for s,a in g.groupby('season'):print(f' {s}: {a.err.mean():+.2f} se {a.err.std()/np.sqrt(len(a)):.2f} n={len(a)}  pts/g {a.pts.mean():.1f} line {a.total_line.mean():.1f}  | margin-spread {a.mc.mean():+.2f} se {a.mc.std()/np.sqrt(len(a)):.2f}')
a=g[g.season>=2023];print(f'G5 2023-26: {a.err.mean():+.2f} se {a.err.std()/np.sqrt(len(a)):.2f} n={len(a)}; over rate {(a.pts>a.total_line).mean()*100:.1f}% under {(a.pts<a.total_line).mean()*100:.1f}%')
fav=a[a.spread_line!=0];cov=np.where(fav.spread_line>0,fav.result>fav.spread_line,fav.result<fav.spread_line);push=(fav.result==fav.spread_line)
print(f'G6 2023-26 fav covers {cov[~push.values].mean()*100:.1f}% (n={(~push).sum()}); home margin-spread {a.mc.mean():+.2f}')
print(f'G7 OT share {g.overtime.mean()*100:.1f}% (all), 2023+ {a.overtime.mean()*100:.1f}%')
# within-season drift: first 6 weeks vs rest, 2023-26
for lab,m in [('wk1-6',a.week<=6),('wk7-12',a.week.between(7,12)),('wk13+',a.week>=13)]:
    x=a[m];print(f' {lab}: err {x.err.mean():+.2f} se {x.err.std()/np.sqrt(len(x)):.2f} n={len(x)}')
