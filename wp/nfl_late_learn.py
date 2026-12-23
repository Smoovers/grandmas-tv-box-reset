"""NFL learn-the-game #5: late-game lead / possession / timeouts / pregame-prior weight (nflverse pbp 2016-2026 REG; train 2016-22, test 2023-26). Arg: dir with pbp<year>.csv.gz and games.csv.
Guesses written BEFORE running:
1. Lead hold rate at the first play at/under 2:00 left (4th qtr, game seconds<=120), whoever has the ball: lead 3 ~85%, lead 7 ~92%, lead 8 ~95%, lead 10 ~97%, lead 14 ~99.5%.
2. Possession is worth >=10 pts of win prob for a team trailing by 1-3 at <=2:00 (ball vs no ball), and for a team trailing by 4-8 it is worth >=8 pts.
3. A trailing team's extra timeout at <=2:00 and within 8 pts adds ~+1.5 pts win prob each (logit slope on trailing-team timeouts, both halves same sign, test CI excludes 0 with enough rows).
4. The pregame closing spread adds <0.002 log loss OOT over lead+time+possession+timeouts at 5:00 left once the lead is >=1 score (diff >=7), but adds >=0.002 when the game is within 3 at 5:00.
5. nflfastR home_wp (the benchmark model that knows the spread) beats my train-only simple table at 5:00 by <0.005 log loss, CI crossing 0.
6. Home leaders hold no better than away leaders late (cf. NHL +4): within +/-3 pts at 2:00 for 1-score leads.
Test = 2023+. No Kalshi NFL in-game prices in the repo, so benchmark = results and nflfastR wp, not a market."""
import sys,glob,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(1)
d=sys.argv[1]
cols=['game_id','season','season_type','game_seconds_remaining','qtr','posteam','home_team','away_team','total_home_score','total_away_score','posteam_timeouts_remaining','defteam_timeouts_remaining','home_wp','spread_line','result','play_type','down']
fr=[pd.read_csv(f,compression='gzip',usecols=cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp*.csv.gz'))]
df=pd.concat(fr);df=df[(df.season_type=='REG')&df.posteam.notna()&df.game_seconds_remaining.notna()&df.result.notna()&(df.result!=0)&df.down.notna()]
df=df.sort_values(['game_id','game_seconds_remaining'],ascending=[True,False])
def snap(T):
    s=df[df.game_seconds_remaining<=T].groupby('game_id').head(1).copy()
    s=s[s.game_seconds_remaining>=T-90]
    s['diff']=s.total_home_score-s.total_away_score          # home minus away
    s['homepos']=(s.posteam==s.home_team).astype(int)
    s['y']=(s.result>0).astype(int)
    s['hto']=np.where(s.homepos==1,s.posteam_timeouts_remaining,s.defteam_timeouts_remaining)
    s['ato']=np.where(s.homepos==1,s.defteam_timeouts_remaining,s.posteam_timeouts_remaining)
    return s
def ci(a,B=1000):
    a=np.asarray(a,float);m=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(B)];return a.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
def ll(p,y):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
s2=snap(120);s2=s2[s2.qtr>=4]
# leader view: leader wins?
s2['lead']=s2['diff'].abs();s2['leader_home']=(s2['diff']>0).astype(int);s2['leader_won']=np.where(s2['diff']>0,s2.y,1-s2.y)
s2['leader_ball']=np.where(s2['diff']>0,s2.homepos,1-s2.homepos)
s2['trail_to']=np.where(s2['diff']>0,s2.ato,s2.hto)   # trailing team's timeouts
s2['lead_to']=np.where(s2['diff']>0,s2.hto,s2.ato)
tr=s2[s2.season<=2022];te=s2[s2.season>=2023]
print('G1 lead hold at <=2:00 (n train/test), hold% train / test')
for lo,hi in [(3,3),(4,6),(7,7),(8,8),(9,10),(11,14),(15,40)]:
    a=tr[(tr.lead>=lo)&(tr.lead<=hi)];b=te[(te.lead>=lo)&(te.lead<=hi)]
    print(f' lead {lo}-{hi}: {a.leader_won.mean()*100:.1f}% (n={len(a)}) / {b.leader_won.mean()*100:.1f}% (n={len(b)})')
print('G2 possession: leader hold with ball vs without')
for lo,hi in [(1,3),(4,8),(9,16)]:
    for nm,dd in [('all',s2),('test',te)]:
        x=dd[(dd.lead>=lo)&(dd.lead<=hi)]
        w=x[x.leader_ball==1].leader_won;wo=x[x.leader_ball==0].leader_won
        print(f' lead {lo}-{hi} {nm}: leader has ball {w.mean()*100:.1f}% (n={len(w)}) vs trailing team has ball {wo.mean()*100:.1f}% (n={len(wo)}); ball worth to trailing team {(w.mean()-wo.mean())*100:+.1f} pts')
print('G3 timeouts: logit slope of trailing-team TOs on trailing win, lead 1-8, controlling lead & ball')
for nm,dd in [('train',tr),('test',te),('all',s2)]:
    x=dd[(dd.lead>=1)&(dd.lead<=8)].copy();x['tw']=1-x.leader_won
    X=np.c_[x.lead,x.leader_ball,x.trail_to,x.lead_to,x.game_seconds_remaining]
    import statsmodels.api as sm
    r=sm.Logit(x.tw.values,sm.add_constant(X)).fit(disp=0)
    print(f' {nm} n={len(x)}: trail TO coef {r.params[3]:+.3f} +/-{r.bse[3]:.3f}, lead TO coef {r.params[4]:+.3f} +/-{r.bse[4]:.3f}; ~{r.params[3]*0.2*100:.1f} pts at p=.2')
print('G6 home vs away leaders, 1-score (1-8), test and train')
for nm,dd in [('train',tr),('test',te)]:
    x=dd[(dd.lead>=1)&(dd.lead<=8)]
    h=x[x.leader_home==1].leader_won;a=x[x.leader_home==0].leader_won
    print(f' {nm}: home leader {h.mean()*100:.1f}% (n={len(h)}) away leader {a.mean()*100:.1f}% (n={len(a)}) gap {(h.mean()-a.mean())*100:+.1f} +/-{100*np.sqrt(h.var()/len(h)+a.var()/len(a)):.1f}')
# G4/G5 at 5:00
s5=snap(300);s5=s5[s5.qtr>=4];s5=s5[s5.spread_line.notna()&s5.home_wp.notna()]
s5['fl']=s5.game_seconds_remaining/300
def feat(x,withspread):
    f=np.c_[np.clip(x['diff'],-21,21),np.clip(x['diff'],-21,21)*x.homepos*0+0, x.homepos,np.clip(x['diff'],-21,21)*x.homepos,(x.hto-x.ato)]
    f=np.c_[f,x.homepos*np.sign(x['diff'])*(np.abs(x['diff'])<=8)]
    if withspread:f=np.c_[f,x.spread_line]
    return f
tr5=s5[s5.season<=2022];te5=s5[s5.season>=2023]
def fit(withspread,mask_tr,mask_te):
    m=LogisticRegression(C=10,max_iter=2000).fit(feat(tr5[mask_tr],withspread),tr5[mask_tr].y)
    return m.predict_proba(feat(te5[mask_te],withspread))[:,1]
for nm,f in [('score gap >=7',lambda x:x['diff'].abs()>=7),('score gap <=3',lambda x:x['diff'].abs()<=3),('all',lambda x:x['diff'].abs()>=0)]:
    mt=f(tr5).values;me=f(te5).values
    pa=fit(False,mt,me);pb=fit(True,mt,me);y=te5[me].y.values
    d=ll(pa,y)-ll(pb,y);m_,lo,hi=ci(d)
    print(f'G4 5:00 {nm}: n test {me.sum()}, spread adds {m_:+.4f} log loss (CI {lo:+.4f}..{hi:+.4f}); ll no-spread {ll(pa,y).mean():.4f} with {ll(pb,y).mean():.4f}')
mt=np.ones(len(tr5),bool);me=np.ones(len(te5),bool);pb=fit(True,mt,me);y=te5.y.values
d=ll(pb,y)-ll(te5.home_wp.values,y);m_,lo,hi=ci(d)
print(f'G5 5:00 test n={len(te5)}: my table(spread) ll {ll(pb,y).mean():.4f}, nflfastR wp ll {ll(te5.home_wp.values,y).mean():.4f}; mine minus nflfastR {m_:+.4f} (CI {lo:+.4f}..{hi:+.4f})')
