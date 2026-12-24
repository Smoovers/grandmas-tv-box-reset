"""NFL learn-the-game #9 (cycle 41): halftime surprise persistence vs the closing spread, turnover/fumble luck, red-zone TD% persistence, run/pass by score state, scripted drives (nflverse pbp 2016-2026 REG + games.csv; train 2016-22, test 2023-26; game-clustered bootstrap). Arg: dir.
Guesses written BEFORE running:
1. 2H margin vs 1H surprise (1H margin minus half the closing spread): coefficient slightly NEGATIVE (-0.15..0) because leaders run clock; certainly not >+0.1 (no 'momentum').
2. Fumble recovery on own fumbles ~50% and does not persist: corr(team prior-4-game own-fumble recovery rate, next game) < 0.05. Prior turnover margin (4 games) adds nothing to next game's (margin - spread): |slope| < 0.1 pts per TO.
3. Red-zone TD% (drives reaching RZ ending TD) persists little season to season (corr < 0.15) while EPA/play persists (corr > 0.3).
4. Q4 early-down pass rate: leading by 9+ < 40%, trailing by 9+ > 65%, tied ~ 55%.
5. First drive of each half has higher TD% than average drive by >= 3 pts (scripted openings).
6. Drive start field position: points per drive rises ~ +0.05 per yard (start at own 20 ~1.3, at own 40 ~2.3).
"""
import sys,glob,numpy as np,pandas as pd
rng=np.random.default_rng(2);d=sys.argv[1]
g=pd.read_csv(d+'/games.csv');g=g[(g.game_type=='REG')&g.result.notna()&g.spread_line.notna()&(g.season>=2016)].copy()
cols=['game_id','season','season_type','play_id','posteam','defteam','home_team','away_team','down','ydstogo','yardline_100','play_type','epa','pass','rush','fumble_lost','fumble','interception','game_seconds_remaining','score_differential','qtr','drive','fixed_drive_result','drive_start_yard_line','drive_play_count','touchdown','posteam_type','total_home_score','total_away_score','drive_inside20','drive_ended_with_score','fumble_recovery_1_team','fumbled_1_team','week','no_play','qb_kneel','qb_spike']
df=pd.concat([pd.read_csv(f,compression='gzip',usecols=lambda c:c in cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp*.csv.gz'))])
df=df[df.season_type=='REG'].sort_values(['game_id','play_id']).reset_index(drop=True)
def boot(x,gid,f,n=1000):
    ug,gi=np.unique(gid,return_inverse=True);out=[]
    for _ in range(n):
        s=rng.integers(0,len(ug),len(ug));w=np.bincount(gi,minlength=len(ug));
        idx=np.concatenate([np.where(gi==k)[0] for k in s[:0]]) if False else None
        out.append(None)
    return None
# ---- G1 halftime
h=df[df.qtr<=2].groupby('game_id').agg(hh=('total_home_score','max'),ha=('total_away_score','max')).reset_index()
h=h.merge(g[['game_id','season','spread_line','result','home_score','away_score']],on='game_id')
h['m1']=h.hh-h.ha;h['m2']=h.result-h.m1;h['s1']=h.m1-0.5*h.spread_line
def reg(a,x,y):
    X=np.column_stack([np.ones(len(a)),a[x]]);b=np.linalg.lstsq(X,a[y].values,rcond=None)[0];return b
def bootb(a,x,y,n=1000):
    ug=a.game_id.values;idx=np.arange(len(a));bs=[]
    for _ in range(n):
        s=rng.integers(0,len(a),len(a));bs.append(reg(a.iloc[s],x,y)[1])
    return np.percentile(bs,[2.5,97.5])
print('G1 2H margin vs 1H surprise (m1-0.5*spread):')
for nm,a in [('train',h[h.season<=2022]),('test',h[h.season>=2023])]:
    b=reg(a,'s1','m2');ci=bootb(a,'s1','m2');print(f' {nm} n={len(a)} slope {b[1]:+.3f} CI {ci[0]:+.3f}..{ci[1]:+.3f}; sd 1H surprise {a.s1.std():.1f}, 2H sd {a.m2.std():.1f}; mean 2H margin {a.m2.mean():+.2f} vs half spread {0.5*a.spread_line.mean():+.2f}')
# does the spread itself have 2H weight 0.5? regress m2 on spread
a=h[h.season>=2023];b=reg(a,'spread_line','m2');print(f' test: 2H margin on spread slope {b[1]:.3f} (0.5 expected)')
# ---- G2 turnovers
tt=df[(df.play_type.isin(['run','pass']))|(df.fumble==1)|(df.interception==1)]
own=df[(df.fumble==1)&df.posteam.notna()].copy()
own['lost']=(own.fumble_lost==1).astype(int)
fg=own.groupby(['season','week','game_id','posteam']).agg(f=('lost','size'),l=('lost','sum')).reset_index()
ints=df[(df.interception==1)&df.posteam.notna()].groupby(['game_id','posteam']).size().rename('int').reset_index()
gl=g[['game_id','season','week','home_team','away_team','spread_line','result']]
rows=[]
for side,opp in [('home_team','away_team'),('away_team','home_team')]:
    x=gl[['game_id','season','week',side,opp,'spread_line','result']].rename(columns={side:'team',opp:'opp'});x['sgn']=1 if side=='home_team' else -1
    x['marg']=x.sgn*x.result;x['sp']=x.sgn*x.spread_line;rows.append(x)
tg=pd.concat(rows);tg=tg.merge(fg.rename(columns={'posteam':'team'})[['game_id','team','f','l']],on=['game_id','team'],how='left').merge(ints.rename(columns={'posteam':'team'}),on=['game_id','team'],how='left')
tg[['f','l','int']]=tg[['f','l','int']].fillna(0)
# opp takeaways: lost fumbles+ints by opp
o=tg[['game_id','team','l','int']].rename(columns={'team':'opp','l':'ol','int':'oint'})
tg=tg.merge(o,on=['game_id','opp']);tg['giveaway']=tg.l+tg.int;tg['takeaway']=tg.ol+tg.oint;tg['tom']=tg.takeaway-tg.giveaway
tg['res']=tg.marg-tg.sp;tg=tg.sort_values(['team','season','week'])
for c in ['f','l','tom','giveaway','takeaway']:
    tg['p4_'+c]=tg.groupby('team')[c].transform(lambda s:s.shift(1).rolling(4,min_periods=4).sum())
t=tg[tg.season>=2016].dropna(subset=['p4_tom'])
print('G2 turnover luck:')
for nm,a in [('train',t[t.season<=2022]),('test',t[t.season>=2023])]:
    ok=a[a.p4_f>=3]
    c1=np.corrcoef(ok.p4_l/ok.p4_f,ok.l/ok.f.clip(lower=1))[0,1] if len(ok) else np.nan
    c2=np.corrcoef(a.p4_tom,a.tom)[0,1];c3=np.corrcoef(a.p4_giveaway,a.giveaway)[0,1]
    b=reg(a.assign(x=a.p4_tom),'x','res')
    bs=[reg(a.assign(x=a.p4_tom).iloc[rng.integers(0,len(a),len(a))],'x','res')[1] for _ in range(500)]
    print(f' {nm} n={len(a)}: corr(prior-4 fumble LOST share, next) {c1:+.3f}; corr prior-4 TO margin vs next game TO margin {c2:+.3f}; giveaways {c3:+.3f}; slope of (margin-spread) on prior-4 TO margin {b[1]:+.3f} CI {np.percentile(bs,2.5):+.3f}..{np.percentile(bs,97.5):+.3f} pts/TO')
allf=own[own.fumble_lost.notna()];print(f' fumbles by offense lost {own.lost.mean()*100:.1f}% (n={len(own)}) -> recovery by offense {100-own.lost.mean()*100:.1f}%')
# ---- G3 red zone TD% season persistence
dr=df[df.posteam.notna()&df.drive.notna()&df.down.notna()].groupby(['game_id','drive']).agg(season=('season','first'),team=('posteam','first'),res=('fixed_drive_result','first'),rz=('yardline_100',lambda s:(s<=20).any()),epa=('epa','sum'),n=('epa','size')).reset_index()
dr=dr[dr.res.notna()]
sr=dr.groupby(['season','team']).apply(lambda a:pd.Series({'rz_n':a.rz.sum(),'rz_td':((a.res=='Touchdown')&a.rz).sum()/max(a.rz.sum(),1),'td_rate':(a.res=='Touchdown').mean(),'epa':a.epa.sum()/a.n.sum()})).reset_index()
sr2=sr.copy();sr2['season']+=1;m=sr.merge(sr2,on=['season','team'],suffixes=('','_p'))
m=m[(m.season>=2017)&(m.season<=2025)]
print('G3 season-to-season persistence (corr this season vs previous), n team-seasons',len(m))
for c in ['rz_td','td_rate','epa']:print(f' {c}: corr {np.corrcoef(m[c],m[c+"_p"])[0,1]:+.3f}')
# ---- G4 run/pass by score state
p=df[(df['pass']==1)|(df.rush==1)].copy();p=p[(p.qb_kneel!=1)&(p.qb_spike!=1)&p.down.isin([1,2])&(p.qtr==4)]
for nm,mk in [('lead 9+',p.score_differential>=9),('lead 1-8',p.score_differential.between(1,8)),('tied',p.score_differential==0),('trail 1-8',p.score_differential.between(-8,-1)),('trail 9+',p.score_differential<=-9)]:
    a=p[mk];print(f' G4 Q4 early-down pass rate {nm}: {a["pass"].mean()*100:.1f}% n={len(a)}')
p1=df[((df['pass']==1)|(df.rush==1))&df.down.isin([1,2])&(df.qtr<=2)&(df.score_differential.abs()<=3)]
print(f' (neutral baseline Q1-2 early down within 3: {p1["pass"].mean()*100:.1f}%)')
# ---- G5/G6 drives
dd=df[df.posteam.notna()&df.drive.notna()&df.down.notna()].groupby(['game_id','drive']).agg(season=('season','first'),qtr=('qtr','first'),res=('fixed_drive_result','first'),start=('yardline_100','first'),fd=('fixed_drive_result','first')).reset_index()
dd=dd[dd.res.notna()&~dd.res.isin(['End of half','Missed field goal']) | dd.res.isin(['Missed field goal'])]
dd=dd[dd.res.notna()];dd['td']=(dd.res=='Touchdown').astype(int);dd['fg']=(dd.res=='Field goal').astype(int);dd['pts']=dd.td*7+dd.fg*3
dd['first_half']=dd.groupby(['game_id',(dd.qtr>=3)]).drive.transform('min')==dd.drive
print('G5 scripted openings: TD% / FG% / points per drive')
for nm,mk in [('first drive of a half',dd.first_half),('other drives',~dd.first_half)]:
    a=dd[mk];print(f' {nm}: TD {a.td.mean()*100:.1f}% FG {a.fg.mean()*100:.1f}% pts/drive {a.pts.mean():.2f} n={len(a)}')
a=dd[dd.first_half];print('  first drive by half: H1 TD%',round(a[a.qtr<=2].td.mean()*100,1),'H2 TD%',round(a[a.qtr>=3].td.mean()*100,1))
dd=dd[dd.start.notna()];dd['bin']=pd.cut(100-dd.start,[0,20,30,40,50,60,70,100])
print('G6 drive start (yards from own goal line) -> pts/drive'); print(dd.groupby('bin',observed=True).agg(pts=('pts','mean'),td=('td','mean'),n=('pts','size')).round(3))
sl=np.polyfit(100-dd.start,dd.pts,1);print(' slope pts per yd of field',round(sl[0],4),'at own20',round(np.polyval(sl,20),2),'own40',round(np.polyval(sl,40),2))
