"""NFL learn-the-game #11 (cycle 54): does season-to-date offense/defense strength add to the CLOSING total/spread? shrink defence harder than offence? Arg: dir (pbp_YYYY.csv.gz + games.csv).
Guesses written BEFORE running:
G1 Predicting a team's game points scored: coefficient on opp defense EPA/play allowed (season-to-date, prior games) is <=0.6x the coefficient on own offense EPA/play (defence is noisier).
G2 Adding both teams' to-date EPA to the closing total gives out-of-time (train<=2022, test 2023+) MSE gain < 0.3 pts^2 (CI spans 0): the close already contains it.
G3 Closing total residual (actual-line) mean within 0.7 of 0 in test, SD 9.5-10.5.
G4 Total residual by week bucket (1-4, 5-9, 10-14, 15-18) within 1.0 of 0 each (no late-season under).
G5 Closing total bucket calibration: high totals (>=48) realised mean within 1.0 of the line; low (<=40) within 1.0.
G6 Dome/closed-roof games score >=1.0 more than the line implies vs outdoor-with-wind>=15 games <= -1.0 (market underprices wind).
Method: team-game rows; to-date EPA/play = mean over team's PRIOR games same season (min 3 games), blended with prior-season mean at 0 weight (no peeking); game-clustered bootstrap.
"""
import sys,glob,numpy as np,pandas as pd
rng=np.random.default_rng(54);d=sys.argv[1]
g=pd.read_csv(d+'/games.csv');g=g[(g.game_type=='REG')&g.result.notna()&(g.season>=2016)&g.total_line.notna()].copy()
cols=['game_id','season','season_type','week','posteam','defteam','play_type','epa']
df=pd.concat([pd.read_csv(f,compression='gzip',usecols=lambda c:c in cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp_*.csv.gz'))])
df=df[(df.season_type=='REG')&df.play_type.isin(['pass','run'])&df.epa.notna()]
t=df.groupby(['game_id','posteam','defteam']).epa.agg(['sum','size']).reset_index()
t.columns=['game_id','team','opp','esum','n']
rows=[]
for s,o,sc,osc in [('home_team','away_team','home_score','away_score'),('away_team','home_team','away_score','home_score')]:
    x=g[['game_id','season','week',s,o,sc,osc,'total_line','spread_line','roof','wind']].copy();x.columns=['game_id','season','week','team','opp','pts','opp_pts','total_line','spread_line','roof','wind'];x['home']=int(s=='home_team');rows.append(x)
tg=pd.concat(rows).merge(t[['game_id','team','esum','n']],on=['game_id','team'],how='inner')
tg['epp']=tg.esum/tg.n
tg=tg.sort_values(['season','team','week'])
# to-date offense (own epp prior games) ; to-date defense allowed (opp's epp vs this team prior games)
d_=tg[['game_id','team','opp','epp','n','esum']].rename(columns={'team':'o','opp':'dteam'})
tg=tg.merge(tg[['game_id','team','epp']].rename(columns={'team':'opp','epp':'opp_epp'}),on=['game_id','opp'])  # opp's offense epp this game = our defense allowed this game
tg=tg.sort_values(['season','team','week'])
def todate(col,key):
    tg[col+'_td']=tg.groupby(['season','team'])[key].transform(lambda s:s.shift().expanding().mean())
    tg[col+'_k']=tg.groupby(['season','team'])[key].transform(lambda s:s.shift().expanding().count())
todate('off','epp');todate('defal','opp_epp')
# opponent's to-date features
o_=tg[['game_id','team','off_td','off_k','defal_td','defal_k']].rename(columns={'team':'opp','off_td':'opp_off_td','off_k':'opp_off_k','defal_td':'opp_def_td','defal_k':'opp_def_k'})
tg=tg.merge(o_,on=['game_id','opp'])
tg=tg[(tg.off_k>=3)&(tg.opp_def_k>=3)&(tg.opp_off_k>=3)&(tg.defal_k>=3)].copy()
tr=tg[tg.season<=2022];te=tg[tg.season>=2023]
def ols(X,y):
    X=np.column_stack([np.ones(len(X)),X]);b=np.linalg.lstsq(X,y,rcond=None)[0];return b
# G1: target = team's EPA/play this game (cleaner than pts), own offense, opp defense allowed
b=ols(tr[['off_td','opp_def_td']].values,tr.epp.values)
ids=tr.game_id.unique();gi={i:j for j,i in enumerate(ids)};grp=[x.index.values for _,x in tr.reset_index(drop=True).assign(_g=tr.game_id.map(gi).values).groupby('_g')]
trr=tr.reset_index(drop=True);bs=[]
for _ in range(500):
    s=rng.integers(0,len(grp),len(grp));ix=np.concatenate([grp[i] for i in s]);bb=ols(trr.loc[ix,['off_td','opp_def_td']].values,trr.epp.values[ix]);bs.append(bb[2]/bb[1])
print(f"G1 EPA/play next game ~ own off + opp def allowed: coef off {b[1]:.3f} def {b[2]:.3f} ratio def/off {b[2]/b[1]:.2f} CI {np.percentile(bs,[2.5,97.5]).round(2)} (n={len(tr)})")
# G2 closing-total add-on, one row per game
gm=tg[tg.home==1].copy();gm['tot']=gm.pts+gm.opp_pts;gm['res']=gm.tot-gm.total_line
gm['feat']=gm.off_td+gm.opp_off_td+gm.opp_def_td+gm.defal_td  # sum of both off + both def allowed
gm['f_off']=gm.off_td+gm.opp_off_td;gm['f_def']=gm.opp_def_td+gm.defal_td
gtr=gm[gm.season<=2022];gte=gm[gm.season>=2023]
b0=ols(gtr[['f_off','f_def']].values,gtr.res.values)
print(f"G2 resid ~ sum-off, sum-def (train): {b0.round(2)}")
pred=np.column_stack([np.ones(len(gte)),gte[['f_off','f_def']].values])@b0
e0=gte.res.values**2;e1=(gte.res.values-pred)**2
def cl(a,f,k=1000):
    ids=a.game_id.values;gg=[x for _,x in pd.Series(range(len(a))).groupby(ids)];out=[]
    for _ in range(k):
        s=rng.integers(0,len(gg),len(gg));ix=np.concatenate([gg[i].values for i in s]);out.append(f(ix))
    return np.percentile(out,[2.5,97.5])
gain=e0.mean()-e1.mean()
print(f"G2 test MSE close-only {e0.mean():.2f} with EPA add-on {e1.mean():.2f} gain {gain:+.2f} CI {cl(gte,lambda ix:e0[ix].mean()-e1[ix].mean()).round(2)} n={len(gte)}")
# G3
r=gte.res.values;print(f"G3 test total resid mean {r.mean():+.2f} CI {cl(gte,lambda ix:r[ix].mean()).round(2)} SD {r.std():.2f}; train mean {gtr.res.mean():+.2f}")
# G4
for lo,hi in [(1,4),(5,9),(10,14),(15,18)]:
    z=gm[(gm.week>=lo)&(gm.week<=hi)];rr=z.res.values;print(f"G4 wk{lo}-{hi}: mean {rr.mean():+.2f} CI {cl(z,lambda ix:rr[ix].mean()).round(1)} n={len(z)} (train {z[z.season<=2022].res.mean():+.2f} test {z[z.season>=2023].res.mean():+.2f})")
# G5
for nm,z in [('<=40',gm[gm.total_line<=40]),('40-48',gm[(gm.total_line>40)&(gm.total_line<48)]),('>=48',gm[gm.total_line>=48])]:
    rr=z.res.values;print(f"G5 total {nm}: resid {rr.mean():+.2f} CI {cl(z,lambda ix:rr[ix].mean()).round(1)} n={len(z)} (train {z[z.season<=2022].res.mean():+.2f} test {z[z.season>=2023].res.mean():+.2f})")
# G6
gm['dome']=gm.roof.isin(['dome','closed']);gm['windy']=(~gm.dome)&(gm.wind>=15)
for nm,z in [('dome',gm[gm.dome]),('outdoor wind>=15',gm[gm.windy]),('outdoor wind<15',gm[(~gm.dome)&(gm.wind<15)])]:
    rr=z.res.values;print(f"G6 {nm}: resid {rr.mean():+.2f} CI {cl(z,lambda ix:rr[ix].mean()).round(1)} n={len(z)} (train {z[z.season<=2022].res.mean():+.2f} test {z[z.season>=2023].res.mean():+.2f})")
# OOT fixes: (A) dome/wind adj fit on train<=2022 scored 2023+; (B) shift by previous season's mean resid (walk-forward) ; (C) both
gm['windy_f']=gm.windy.astype(float);gm['dome_f']=gm.dome.astype(float)
bw=ols(gtr.assign(windy_f=gm.windy_f,dome_f=gm.dome_f)[['dome_f','windy_f']].values if False else gm.loc[gtr.index,['dome_f','windy_f']].values,gtr.res.values)
pa=np.column_stack([np.ones(len(gte)),gm.loc[gte.index,['dome_f','windy_f']].values])@bw
prev=gm.groupby('season').res.mean().shift();pb=gte.season.map(prev).values
ea=(gte.res.values-pa)**2;eb=(gte.res.values-pb)**2;ec=(gte.res.values-pa-pb)**2
print(f"OOT A weather(dome {bw[1]:+.2f}, wind {bw[2]:+.2f} fit train): MSE {e0.mean():.2f}->{ea.mean():.2f} gain {e0.mean()-ea.mean():+.2f} CI {cl(gte,lambda ix:e0[ix].mean()-ea[ix].mean()).round(2)}")
print(f"OOT B prev-season mean-resid shift (prev means {prev.round(2).to_dict()}): gain {e0.mean()-eb.mean():+.2f} CI {cl(gte,lambda ix:e0[ix].mean()-eb[ix].mean()).round(2)}")
print(f"OOT C both: gain {e0.mean()-ec.mean():+.2f} CI {cl(gte,lambda ix:e0[ix].mean()-ec[ix].mean()).round(2)}")
print('mean resid by season',gm.groupby('season').res.mean().round(2).to_dict())
