"""NFL learn-the-game #10 (cycle 50): what persists (skill) vs what is luck, by team-season odd/even game split; home penalty edge. nflverse pbp 2016-2026 REG. Arg: dir.
Guesses written BEFORE running:
G1 Home teams commit fewer penalties than away by 0.1-0.4 per game (accepted-penalty count), yards diff < 3.
G2 Team penalties/game persist weakly (odd/even split r < 0.25); pass EPA/play persists more than rush EPA/play (r_pass - r_rush >= 0.2).
G3 Sack rate allowed (sacks / dropbacks) persists (r >= 0.4) more than interception rate per attempt (r <= 0.2).
G4 Explosive pass rate (20+ yd) persists less than pass success rate (r_expl < r_succ).
G5 Defense pass EPA allowed persists less than offense pass EPA (r_def < r_off by >= 0.1).
G6 Penalty rate of a team is predictable by the closing spread underdog (favourites get fewer flags): fav-underdog penalty gap in [-0.3,0] per game.
Method: team-season (>=14 games), odd weeks vs even weeks, Pearson r with bootstrap over team-seasons (n~300+). Compare with 'what the market would imply' = zero persistence is not market-based; no market quote for these, truth only.
"""
import sys,glob,numpy as np,pandas as pd
rng=np.random.default_rng(5);d=sys.argv[1]
g=pd.read_csv(d+'/games.csv');g=g[(g.game_type=='REG')&g.result.notna()&(g.season>=2016)]
cols=['game_id','season','season_type','week','posteam','defteam','home_team','away_team','play_type','epa','pass','rush','success','yards_gained','sack','interception','penalty','penalty_team','penalty_yards','qb_dropback','pass_attempt','play_type','no_play']
df=pd.concat([pd.read_csv(f,compression='gzip',usecols=lambda c:c in cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp_*.csv.gz'))])
df=df[df.season_type=='REG']
# G1/G6 penalties
p=df[(df.penalty==1)&df.penalty_team.notna()].copy()
pg=p.groupby(['game_id','penalty_team']).agg(n=('penalty','size'),y=('penalty_yards','sum')).reset_index().rename(columns={'penalty_team':'team'})
rows=[]
for s,o in [('home_team','away_team'),('away_team','home_team')]:
    x=g[['game_id','season','week',s,o,'spread_line']].rename(columns={s:'team',o:'opp'});x['home']=int(s=='home_team');x['sp']=x.spread_line*(1 if s=='home_team' else -1);rows.append(x)
tg=pd.concat(rows).merge(pg,on=['game_id','team'],how='left').fillna({'n':0,'y':0})
def cl(a,f,k=1000):
    ids=a.game_id.unique();gi={i:j for j,i in enumerate(ids)};a=a.assign(_g=a.game_id.map(gi));grp=[x.index.values for _,x in a.groupby('_g')]
    out=[]
    for _ in range(k):
        s=rng.integers(0,len(grp),len(grp));out.append(f(a.loc[np.concatenate([grp[i] for i in s])]))
    return np.percentile(out,[2.5,97.5])
h=tg[tg.home==1];a_=tg[tg.home==0]
for nm,t in [('all',tg[tg.season>=2016])]:
    hh=tg[tg.home==1].set_index('game_id');aa=tg[tg.home==0].set_index('game_id');m=hh.join(aa,lsuffix='_h',rsuffix='_a')
    m['dn']=m.n_h-m.n_a;m['dy']=m.y_h-m.y_a;m['game_id']=m.index;m=m.reset_index(drop=True)
    print(f"G1 penalties/game home {m.n_h.mean():.3f} away {m.n_a.mean():.3f} diff {m.dn.mean():+.3f} CI {cl(m,lambda z:z.dn.mean())}; yards home {m.y_h.mean():.1f} away {m.y_a.mean():.1f} diff {m.dy.mean():+.2f} CI {cl(m,lambda z:z.dy.mean())}")
    m['fav_h']=(m.sp_h<0)
    m['favn']=np.where(m.sp_h<0,m.n_h,m.n_a);m['dogn']=np.where(m.sp_h<0,m.n_a,m.n_h);m['fd']=m.favn-m.dogn
    print(f"G6 fav minus dog penalties/game {m.fd.mean():+.3f} CI {cl(m,lambda z:z.fd.mean())} (excluding pick'em n={ (m.sp_h!=0).sum()})")
# G2-5 persistence
o=df[(df.play_type.isin(['pass','run']))&df.posteam.notna()].copy()
o['ep']=o.epa;o['pas']=(o.play_type=='pass')|(o.qb_dropback==1)
o['expl']=(o.yards_gained>=20)
o['par']=(o.week%2)
def side(frame,key):
    return frame.groupby(['season',key,'par'])
res={}
def feat(name,sel,col,key,fn='mean'):
    x=o[sel]
    t=x.groupby(['season',key,'par'])[col].agg(['mean','size']).reset_index()
    pv=t.pivot_table(index=['season',key],columns='par',values='mean').dropna();pv.columns=['even','odd']
    nn=t.pivot_table(index=['season',key],columns='par',values='size').dropna();pv=pv[(nn.min(axis=1)>=60).reindex(pv.index).fillna(False)]
    r=np.corrcoef(pv.even,pv.odd)[0,1];bs=[]
    for _ in range(1000):
        s=rng.integers(0,len(pv),len(pv));bs.append(np.corrcoef(pv.even.values[s],pv.odd.values[s])[0,1])
    ci=np.percentile(bs,[2.5,97.5]);print(f' {name}: r={r:+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(pv)}  (Spearman-Brown full-season ~{2*r/(1+r):.2f})');res[name]=r
print('Persistence (odd vs even weeks, team-seasons)')
pas=o[o.pas&o.epa.notna()]
for key,lab in [('posteam','off'),('defteam','def')]:
    feat(f'{lab} pass EPA/db',o.pas&o.epa.notna(),'epa',key)
    feat(f'{lab} rush EPA/play',(o.play_type=='run')&o.epa.notna(),'epa',key)
    feat(f'{lab} pass success',o.pas&o.success.notna(),'success',key)
    feat(f'{lab} explosive pass rate',(o.play_type=='pass'),'expl',key)
    feat(f'{lab} sack rate per dropback',o.pas,'sack',key)
    feat(f'{lab} INT per pass play',(o.play_type=='pass'),'interception',key)
# penalties persistence
pt=tg[tg.season>=2016].copy();pt['par']=pt.week%2
pv=pt.groupby(['season','team','par']).n.mean().reset_index().pivot_table(index=['season','team'],columns='par',values='n').dropna()
r=np.corrcoef(pv[0],pv[1])[0,1];bs=[np.corrcoef(pv[0].values[s],pv[1].values[s])[0,1] for s in [rng.integers(0,len(pv),len(pv)) for _ in range(1000)]]
print(f' penalties/game: r={r:+.3f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] n={len(pv)}')
