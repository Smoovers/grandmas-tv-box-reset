"""NBA season knowledge + availability test. Data: sportsdataverse ESPN player/team box (dir arg). Seasons keyed by end year (2027 = 2026-27).
Part 1: team profile + rotation snapshot for the current season -> docs/KNOWLEDGE_NBA.md + wp/nba_knowledge.json
Part 2: out-of-time test: does knowing who is OUT (rotation minutes lost, weighted by player quality) improve a team-rating margin model?
Caveat: 'out' = rotation player who did not play that game (proxy for the pregame inactive list; also includes in-game injuries/DNP-CD) -> slight look-ahead, labelled."""
import sys,json,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
D=sys.argv[1];YRS=range(2022,2028);CUR=2027
P=pd.concat([pd.read_parquet(f"{D}/player_box_{y}.parquet") for y in YRS]);T=pd.concat([pd.read_parquet(f"{D}/team_box_{y}.parquet") for y in YRS])
P=P[P.season_type==2].copy();T=T[T.season_type==2].drop_duplicates(["game_id","team_id"]).copy()
for c in ['minutes','points','field_goals_made','field_goals_attempted','free_throws_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','assists','steals','blocks','turnovers','fouls','plus_minus','three_point_field_goals_made','three_point_field_goals_attempted','rebounds']:
    P[c]=pd.to_numeric(P[c],errors='coerce').fillna(0)
P['game_date']=pd.to_datetime(P.game_date);T['game_date']=pd.to_datetime(T.game_date)
P['played']=(P.minutes>0)&(~P.did_not_play.fillna(False).astype(bool))
P['gs']=P.points+.4*P.field_goals_made-.7*P.field_goals_attempted-.4*(P.free_throws_attempted-P.free_throws_made)+.7*P.offensive_rebounds+.3*P.defensive_rebounds+P.steals+.7*P.assists+.7*P.blocks-.4*P.fouls-P.turnovers
# ---------- team game table
T['poss']=T.field_goals_attempted-T.offensive_rebounds+T.turnovers+.44*T.free_throws_attempted
T=T.sort_values(['game_date','game_id'])
opp=T[['game_id','team_id','poss','field_goals_attempted','offensive_rebounds','turnovers','free_throws_attempted','field_goals_made','three_point_field_goals_made','three_point_field_goals_attempted','free_throws_made','defensive_rebounds']].rename(columns=lambda c:'o_'+c if c not in('game_id',) else c).rename(columns={'o_team_id':'opponent_team_id'})
T=T.merge(opp,on=['game_id','opponent_team_id'],how='left')
T['margin']=T.team_score-T.opponent_team_score;T['home']=(T.team_home_away=='home').astype(int)
pos=(T.poss+T.o_poss)/2;T['pace']=pos;T['ortg']=100*T.team_score/pos;T['drtg']=100*T.opponent_team_score/pos
# ---------- Part 1 snapshot
c=T[T.season==CUR].copy()
def prof(g):
    g=g.sort_values('game_date');n=len(g);pp=g.pace.sum()
    efg=(g.field_goals_made.sum()+.5*g.three_point_field_goals_made.sum())/g.field_goals_attempted.sum()
    oefg=(g.o_field_goals_made.sum()+.5*g.o_three_point_field_goals_made.sum())/g.o_field_goals_attempted.sum()
    return pd.Series(dict(gp=n,w=int(g.team_winner.sum()),ortg=100*g.team_score.sum()/pp,drtg=100*g.opponent_team_score.sum()/pp,pace=g.pace.mean(),
      efg=efg,oefg=oefg,tov=g.turnovers.sum()/g.poss.sum(),orb=g.offensive_rebounds.sum()/(g.offensive_rebounds.sum()+g.o_defensive_rebounds.sum()),
      ftr=g.free_throws_attempted.sum()/g.field_goals_attempted.sum(),tpar=g.three_point_field_goals_attempted.sum()/g.field_goals_attempted.sum(),
      l10=g.margin.tail(10).mean(),margin=g.margin.mean(),home_m=g[g.home==1].margin.mean(),away_m=g[g.home==0].margin.mean()))
tp=c.groupby('team_abbreviation').apply(prof,include_groups=False);tp['net']=tp.ortg-tp.drtg;tp=tp.sort_values('net',ascending=False)
cp=P[P.season==CUR];tg=cp.groupby('team_abbreviation').game_id.nunique()
rot={};out_now={}
for ab,g in cp.groupby('team_abbreviation'):
    games=g.sort_values('game_date').game_id.drop_duplicates().tolist();ng=len(games);last3=games[-3:]
    pl=g[g.played].groupby(['athlete_id','athlete_display_name']).agg(gp=('game_id','nunique'),mpg=('minutes','mean'),ppg=('points','mean'),rpg=('rebounds','mean'),apg=('assists','mean'),
        pm=('plus_minus','mean'),gsm=('gs','sum'),mn=('minutes','sum'),st=('starter','mean')).reset_index()
    pl['gs36']=36*pl.gsm/pl.mn;pl['missed']=ng-pl.gp
    top=pl.sort_values('mpg',ascending=False).head(9)
    rot[ab]=[dict(name=r.athlete_display_name,gp=int(r.gp),mpg=round(r.mpg,1),ppg=round(r.ppg,1),rpg=round(r.rpg,1),apg=round(r.apg,1),gs36=round(r.gs36,1),pm=round(r.pm,1)) for r in top.itertuples()]
    reg=pl[(pl.mpg>=20)&(pl.gp>=ng*.4)]
    lastp=set(g[g.game_id==games[-1]][g.played].athlete_id)
    out_now[ab]=[r.athlete_display_name for r in reg.itertuples() if r.athlete_id[0] if r.athlete_id not in lastp] if False else [r.athlete_display_name for r in reg.itertuples() if r.athlete_id not in lastp]
json.dump(dict(asof=str(c.game_date.max().date()),teams=tp.round(3).reset_index().to_dict('records'),rotation=rot,not_in_last_game=out_now),open('wp/nba_knowledge.json','w'),indent=1)
L=[f"# NBA 2026-27 knowledge (through {c.game_date.max().date()})\n","Auto-built by wp/nba_season_knowledge.py from ESPN box scores. ORtg/DRtg per 100 poss.\n","| team | W-L | ORtg | DRtg | Net | L10 margin | pace | eFG | opp eFG | TOV% | ORB% | 3PAr |","|---|---|---|---|---|---|---|---|---|---|---|---|"]
for ab,r in tp.iterrows(): L.append(f"| {ab} | {int(r.w)}-{int(r.gp-r.w)} | {r.ortg:.1f} | {r.drtg:.1f} | {r.net:+.1f} | {r.l10:+.1f} | {r.pace:.1f} | {r.efg:.3f} | {r.oefg:.3f} | {100*r.tov:.1f} | {100*r.orb:.1f} | {r.tpar:.2f} |")
L+=["\n## Rotations (top 9 by mpg; gs36 = box game-score per 36)\n"]
for ab in tp.index:
    L.append(f"**{ab}**: "+"; ".join(f"{p['name']} {p['mpg']}m {p['ppg']}/{p['rpg']}/{p['apg']} gs36 {p['gs36']} ({p['gp']}gp)" for p in rot[ab][:8]))
    if out_now[ab]: L.append(f"  - regulars NOT in their last game: {', '.join(out_now[ab])}")
open('docs/KNOWLEDGE_NBA.md','w').write("\n".join(L)+"\n")
print("\n".join(L[:36]))
# ---------- Part 2 availability test
T=T.sort_values(['game_date','game_id']).reset_index(drop=True)
# player quality: shrunk running gs36 prior to each game (carry prior seasons), minutes expectation: running mpg last 10 games played-or-not (team games)
pq={};pm={}   # pid -> [gs_sum,min_sum] ; pid -> list of last-10 team-game minutes
tg=P.sort_values('game_date').groupby('game_id')
Pg={gid:g for gid,g in tg}
TG={g:d for g,d in T.groupby('game_id')}
PP={}
for g,d in P[P.played].groupby('game_id'):
    PP[g]={t:x for t,x in d.groupby('team_id')}
rows=[];hist={}  # team -> list of recent margins; season avg
lastend={};cnt={}
PR=25.0 # prior minutes weight (gs36 prior = league avg 15)
qsum={};qmin={}
tmin={}   # (team,pid)-> deque of minutes in last 12 team games
from collections import defaultdict,deque
tmin=defaultdict(lambda:deque(maxlen=12));tpl=defaultdict(set)  # team -> players seen recently
tm=defaultdict(list);tseason={}
gids=T.drop_duplicates('game_id')[['game_id','game_date','season']].sort_values(['game_date','game_id'])
def q(pid): return (qsum.get(pid,0)+PR*15/36)/(qmin.get(pid,0)+PR)*36
for gid,gd,se in gids.itertuples(index=False):
    tg_=TG.get(gid)
    if tg_ is None: continue
    if len(tg_)!=2 or gid not in Pg: continue
    pg=Pg[gid];feat={};PPt={tt:x.set_index('athlete_id').minutes.to_dict() for tt,x in PP.get(gid,{}).items()}
    for r in tg_.itertuples():
        t=r.team_id;h=tm[(t,se)];prev=tm[(t,se-1)]
        n=len(h);pri=0.7*(np.mean(prev) if prev else 0.0)
        # availability: expected minutes from last 12 games' minutes per player (team-level)
        recent=tmin[t]  # deque of dict pid->min
        expm=defaultdict(float)
        for d_ in recent:
            for pid,m in d_.items(): expm[pid]+=m/len(recent)
        played=PPt.get(t,{})
        loss=0.0
        for pid,m in expm.items():
            if m>=12 and pid not in played: loss+=m*(q(pid)-12)/36   # missing minutes valued vs a ~12 gs36 replacement
        feat[t]=(n,np.mean(h) if h else 0.0,pri,loss,r.home,r.margin)
    a,b=tg_.iloc[0],tg_.iloc[1]
    if a.home==1: hh,aa=a,b
    else: hh,aa=b,a
    fh,fa=feat[hh.team_id],feat[aa.team_id]
    rows.append(dict(gid=gid,date=gd,season=se,nh=fh[0],na=fa[0],mh=fh[1],ma=fa[1],ph=fh[2],pa=fa[2],lh=fh[3],la=fa[3],y=hh.margin))
    # update state after game
    for r in tg_.itertuples():
        tm[(r.team_id,se)].append(r.margin)
        tmin[r.team_id].append(dict(PPt.get(r.team_id,{})))
    for r in pg[pg.played].itertuples():
        qsum[r.athlete_id]=qsum.get(r.athlete_id,0)+r.gs;qmin[r.athlete_id]=qmin.get(r.athlete_id,0)+r.minutes
R=pd.DataFrame(rows);R['home_win']=(R.y>0).astype(int)
def rating(n,m,p,k): return (n*m+k*p)/(n+k)
def build(k):
    return rating(R.nh,R.mh,R.ph,k)-rating(R.na,R.ma,R.pa,k)
tr=R[(R.season<=2025)&(R.nh>=5)&(R.na>=5)];te=R[(R.season>=2026)&(R.nh>=5)&(R.na>=5)]
print("games train",len(tr),"test",len(te))
def ll(p,y): p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
best=None
for k in (5,10,15,25,40):
    X=np.c_[build(k)[tr.index]];m=LogisticRegression(C=1e6).fit(X,tr.home_win);l=ll(m.predict_proba(X)[:,1],tr.home_win).mean();print(' k',k,'train ll %.4f'%l)
    if best is None or l<best[0]: best=(l,k)
k=best[1];print('chosen k',k)
rd=build(k)
def fit(cols):
    X=lambda d:np.c_[tuple(c(d) for c in cols)]
    m=LogisticRegression(C=1e6).fit(X(tr),tr.home_win);return m,X
A=[lambda d:rd[d.index]]
B=A+[lambda d:(d.la-d.lh)]
mA,XA=fit(A);mB,XB=fit(B)
pA=mA.predict_proba(XA(te))[:,1];pB=mB.predict_proba(XB(te))[:,1]
print('coef A',mA.coef_,mA.intercept_,'coef B',mB.coef_)
dd=ll(pA,te.home_win.values)-ll(pB,te.home_win.values)
rng=np.random.default_rng(1);n=len(dd);bs=[dd[rng.integers(0,n,n)].mean() for _ in range(2000)]
print('TEST n=%d logloss A %.4f B(avail) %.4f gain %.5f CI %.5f..%.5f'%(n,ll(pA,te.home_win.values).mean(),ll(pB,te.home_win.values).mean(),dd.mean(),*np.percentile(bs,[2.5,97.5])))
print('Brier A %.4f B %.4f; home-win base %.3f'%(((pA-te.home_win)**2).mean(),((pB-te.home_win)**2).mean(),te.home_win.mean()))
# calibration by predicted decile
te=te.assign(pA=pA,pB=pB)
for nm in ('pA','pB'):
    te['b']=pd.cut(te[nm],[0,.2,.35,.5,.65,.8,1])
    print(nm,te.groupby('b',observed=True).agg(n=('home_win','size'),pred=(nm,'mean'),act=('home_win','mean')).round(3).to_dict('list'))
# big-loss games: both-sides check
big=te[(te.lh-te.la).abs()>=1.5];print('games with big availability gap n=%d; resid (act-pA) toward the healthier side:'%len(big))
sg=np.sign(big.la-big.lh);print(' mean (home_win-pA)*sign = %.3f'%(((big.home_win-big.pA)*sg).mean()))
