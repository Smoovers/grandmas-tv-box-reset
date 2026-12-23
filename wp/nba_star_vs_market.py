"""NBA star-out vs the CLOSING SPREAD + scoring-trend learn-the-game. Data: sportsdataverse (s/pb/p parquet in dir arg).
GUESSES written BEFORE running:
1. Star out = one of a team's top-2 players by minutes over its last 15 games did not play (DNP). Market mostly prices it; residual (margin - spread) for the team missing a star is -1.0 pts or worse (market under-adjusts, but small: |res|<2).
2. Two or more top-3 guys out costs the team more than one (roughly additive, ~-2 pts vs spread).
3. Star out hurts home and away teams the same vs spread.
4. Adding star-out flags to the closing-spread win-prob model does NOT improve out-of-time log loss by >0.001 (market is the answer).
5. NBA total points per game keep rising ~+1/season (2022 ~ 223 -> 2026-27 ~ 230+), spread-implied margin SD stays ~13.5.
6. Home margin resid vs spread in 2025-26+ is ~0 (+/-0.5): market already knows home court shrank.
Train = seasons<=2025 (through 2024-25), test = 2026+ (2025-26, 2026-27)."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
D=sys.argv[1];Y=range(2022,2028)
S=pd.concat([pd.read_parquet(f"{D}/s{y}.parquet",columns=["game_id","game_date","season","season_type","home_id","away_id","home_score","away_score","status_type_completed"]) for y in Y])
S=S[(S.season_type==2)&S.status_type_completed.fillna(False)].drop_duplicates("game_id")
sp=[]
for y in Y:
    p=pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"])
    p=p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"])
    sp.append(p.groupby("game_id").home_team_spread.first().reset_index())
S=S.merge(pd.concat(sp),on="game_id",how="inner");S["game_date"]=pd.to_datetime(S.game_date)
S["m"]=S.home_score-S.away_score
sg=1 if np.corrcoef(S.m,S.home_team_spread)[0,1]>0 else -1
S["exp"]=sg*S.home_team_spread;S["res"]=S.m-S.exp
B=pd.concat([pd.read_parquet(f"{D}/pb{y}.parquet",columns=["game_id","game_date","team_id","athlete_id","minutes","did_not_play","active"]) for y in Y])
B=B.drop_duplicates(['game_id','athlete_id']);B['game_date']=pd.to_datetime(B.game_date)
B['min']=B.minutes.fillna(0);B.loc[B.did_not_play.fillna(False).astype(bool),'min']=0
B['out']=((B['min']==0)).astype(int)
# per team, per game: list of players with prior-15-team-game avg minutes (only games where they played counted via their own history window: use team games)
tg=B.groupby(['team_id','game_date']).size().reset_index()[['team_id','game_date']].sort_values(['team_id','game_date'])
res={}
for t,g in B.groupby('team_id'):
    g=g.sort_values('game_date');dates=sorted(g.game_date.unique())
    piv=g.pivot_table(index='game_date',columns='athlete_id',values='min',aggfunc='sum').reindex(dates).fillna(0)
    outp=g.pivot_table(index='game_date',columns='athlete_id',values='out',aggfunc='max').reindex(dates)
    gid=g.groupby('game_date').game_id.first()
    for i,d in enumerate(dates):
        if i<15: continue
        prev=piv.iloc[i-15:i];avg=prev.mean().sort_values(ascending=False)
        top=avg.index[:3]
        # a player 'out' only counts if he was a regular (top3 by prior mpg) and appears as DNP/0 this game or absent from the box
        o=[]
        for a in top:
            if a in outp.columns and not np.isnan(outp.at[d,a]): o.append(int(outp.at[d,a]))
            else: o.append(1)  # absent from box = not playing (traded/inactive)
        res[(gid[d],t)]=(o[0],o[1],o[2],avg.iloc[0],avg.iloc[1])
R=pd.DataFrame([(k[0],k[1],*v) for k,v in res.items()],columns=['game_id','team_id','o1','o2','o3','m1','m2'])
R['star']=((R.o1+R.o2)>=1).astype(int);R['n3']=R.o1+R.o2+R.o3
H=S.merge(R.add_suffix('_h'),left_on=['game_id','home_id'],right_on=['game_id_h','team_id_h']).merge(R.add_suffix('_a'),left_on=['game_id','away_id'],right_on=['game_id_a','team_id_a'])
print('games with both teams having 15 gp history',len(H))
H['test']=(H.season>=2026).astype(int)
def se(x):return x.std()/max(len(x),1)**.5
for nm,d in [('train',H[H.test==0]),('test',H[H.test==1])]:
    print(f"\n== {nm} n={len(d)} resid vs spread mean {d.res.mean():.2f}+/-{se(d.res):.2f}")
    for lab,mask in [('home star out only',(d.star_h==1)&(d.star_a==0)),('away star out only',(d.star_h==0)&(d.star_a==1)),('both',(d.star_h==1)&(d.star_a==1)),('neither',(d.star_h==0)&(d.star_a==0)),
                     ('home n3>=2, away 0',(d.n3_h>=2)&(d.n3_a==0)),('away n3>=2, home 0',(d.n3_a>=2)&(d.n3_h==0)),('home top1 out',(d.o1_h==1)&(d.star_a==0)),('away top1 out',(d.o1_a==1)&(d.star_h==0))]:
        g=d[mask];print(f"  {lab:22s} n={len(g):5d} resid {g.res.mean():6.2f} +/- {se(g.res):.2f}  mean spread {g.exp.mean():6.2f}")
    # regression res ~ star_h - star_a
    X=np.c_[np.ones(len(d)),d.star_h,d.star_a,d.n3_h,d.n3_a];b,*_=np.linalg.lstsq(X,d.res.values,rcond=None);r=d.res.values-X@b;cv=np.linalg.inv(X.T@X)*r.var(ddof=5)
    print('  OLS res~1+star_h+star_a+n3_h+n3_a',b.round(2),'se',np.sqrt(np.diag(cv)).round(2))
# OOT log loss
tr=H[H.test==0];te=H[H.test==1]
sd=tr.res.std();print('\nres SD train',round(sd,2),'test',round(te.res.std(),2))
def ll(y,p):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
y_tr=(tr.m>0).astype(int).values;y_te=(te.m>0).astype(int).values
base_te=norm.cdf(te.exp/sd)
def Z(d,extra):return np.c_[d.exp/10]if not extra else np.c_[d.exp/10,d.star_h,d.star_a,d.n3_h,d.n3_a]
m0=LogisticRegression(C=10).fit(Z(tr,0),y_tr);m1=LogisticRegression(C=10).fit(Z(tr,1),y_tr)
l0=ll(y_te,m0.predict_proba(Z(te,0))[:,1]);l1=ll(y_te,m1.predict_proba(Z(te,1))[:,1]);d=l0-l1
rng=np.random.default_rng(0);bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
print(f"log loss spread-only {l0.mean():.4f}  +star flags {l1.mean():.4f}  gain {d.mean():+.4f}  CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}  coefs {m1.coef_.round(3)}")
print('normal(spread/sd) logloss',round(ll(y_te,base_te).mean(),4))
# scoring trend and home court
S2=S.copy();S2['tot']=S2.home_score+S2.away_score
print('\nby season: n, total pts, home margin, spread-implied home margin, resid mean, resid SD')
for s,g in S2.groupby('season'):print(s,len(g),round(g.tot.mean(),1),round(g.m.mean(),2),round(g.exp.mean(),2),f"{g.res.mean():.2f}+/-{se(g.res):.2f}",round(g.res.std(),2))
