"""NFL season knowledge + 'does it beat the line' test. Data dir arg: pbp_YYYY.csv.gz (2018-2026), games.csv (nfldata, spread_line = home favoured pts), inj.csv.
Part 1: 2026 team + QB profile -> docs/KNOWLEDGE_NFL.md, wp/nfl_knowledge.json
Part 2 (out of time, train 2018-22, test 2023-26 reg season): do pre-game rolling EPA ratings / starting-QB quality / recent form explain the residual (result - spread) or the total residual (total - total_line)? i.e. is the market missing anything we can know from team and player performance?"""
import sys,json,numpy as np,pandas as pd
D=sys.argv[1];CUR=2026
cols=['game_id','season','week','season_type','posteam','defteam','home_team','away_team','play_type','epa','pass','rush','qb_dropback','sack','interception','fumble_lost','passer_player_id','passer_player_name','cpoe','success','down','ydstogo','wp','half_seconds_remaining','game_seconds_remaining','yardline_100','touchdown','pass_attempt','score_differential']
pb=pd.concat([pd.read_csv(f"{D}/pbp_{y}.csv.gz",usecols=lambda c:c in cols,low_memory=False) for y in range(2018,CUR+1)])
pb=pb[(pb.season_type=='REG')&pb.epa.notna()&pb.posteam.notna()&pb.play_type.isin(['pass','run'])].copy()
G=pd.read_csv(f"{D}/games.csv");G=G[(G.season>=2018)&(G.game_type=='REG')&G.result.notna()].copy()
# per team-game offense / defense stats
pb['db']=pb.qb_dropback.fillna(0)
g=pb.groupby(['game_id','posteam']).agg(plays=('epa','size'),epa=('epa','sum'),db=('db','sum'),pass_epa=('epa',lambda s:0)).reset_index()
pe=pb[pb['pass']==1].groupby(['game_id','posteam']).epa.agg(['sum','size']).rename(columns={'sum':'pepa','size':'pn'}).reset_index()
re_=pb[pb['rush']==1].groupby(['game_id','posteam']).epa.agg(['sum','size']).rename(columns={'sum':'repa','size':'rn'}).reset_index()
g=g.drop(columns='pass_epa').merge(pe,how='left').merge(re_,how='left').fillna(0)
g['epp']=g.epa/g.plays
# scheduled merge: each game: home/away rows
rows=[]
for r in G.itertuples():
    for side in ('home','away'):
        t=getattr(r,side+'_team');o=getattr(r,('away' if side=='home' else 'home')+'_team')
        rows.append((r.game_id,r.season,r.week,t,o,side=='home'))
TG=pd.DataFrame(rows,columns=['game_id','season','week','team','opp','home'])
TG=TG.merge(g.rename(columns={'posteam':'team'}),on=['game_id','team'],how='left').rename(columns={'epp':'off_epp','plays':'off_plays'})
dd=g[['game_id','posteam','epp','plays']].rename(columns={'posteam':'opp','epp':'def_epp_allowed','plays':'def_plays'})
TG=TG.merge(dd,on=['game_id','opp'],how='left')
TG=TG.sort_values(['season','week','game_id']).reset_index(drop=True)
# --- QB dropback EPA per game
q=pb[pb.db==1].dropna(subset=['passer_player_id']) if False else pb[(pb.db==1)&pb.passer_player_id.notna()]
qg=q.groupby(['game_id','posteam','passer_player_id','passer_player_name']).agg(db=('epa','size'),epa=('epa','sum')).reset_index()
qg=qg.merge(G[['game_id','season','week']],on='game_id')
# --- Part 1 snapshot
c=TG[TG.season==CUR].dropna(subset=['off_epp'])
last=c.week.max()
snap=c.groupby('team').agg(gp=('game_id','nunique'),off=('off_epp','mean'),dfn=('def_epp_allowed','mean'),plays=('off_plays','mean'))
snap['net']=snap.off-snap.dfn
cur=pb[pb.season==CUR]
def agg(ps):
    return pd.Series(dict(pass_epa=ps[ps['pass']==1].epa.mean(),run_epa=ps[ps['rush']==1].epa.mean(),pass_rate=(ps['pass']==1).mean(),
      neutral_pass=(ps[(ps.down<=2)&(ps.wp.between(.2,.8))&(ps.half_seconds_remaining>120)]['pass']==1).mean(),sack=ps.sack.mean(),succ=ps.success.mean()))
off=cur.groupby('posteam').apply(agg,include_groups=False);dfe=cur.groupby('defteam').apply(agg,include_groups=False)
snap=snap.join(off).join(dfe[['pass_epa','run_epa']].add_prefix('allowed_')).sort_values('net',ascending=False)
qc=qg[qg.season==CUR].groupby(['passer_player_id','passer_player_name','posteam']).agg(g=('game_id','nunique'),db=('db','sum'),epa=('epa','sum')).reset_index()
qc['epa_db']=qc.epa/qc.db;qc=qc[qc.db>=60].sort_values('epa_db',ascending=False)
cp=cur[cur.db==1].groupby('passer_player_id').agg(cpoe=('cpoe','mean'),sack=('sack','mean'),inte=('interception','mean'))
qc=qc.merge(cp,on='passer_player_id')
inj=pd.read_csv(f"{D}/inj.csv");lw=inj[inj.season==CUR].week.max();ij=inj[(inj.season==CUR)&(inj.week==lw)&inj.report_status.isin(['Out','Doubtful','Questionable'])]
imp=ij[ij.position.isin(['QB','RB','WR','TE','T','G','C','OT','OG','OL','DE','DT','LB','CB','S','DL','DB'])]
L=[f"# NFL {CUR} knowledge (through week {last}; injuries from week {lw} report)\n","EPA/play from nflverse pbp. Off = EPA/play when on offense; Def = EPA/play allowed (lower is better). Net = Off - Def.\n","| team | Off | Def | Net | pass EPA | run EPA | allowed pass | allowed run | pass rate | neutral pass | sack% | plays/g |","|---|---|---|---|---|---|---|---|---|---|---|---|"]
for t,r in snap.iterrows(): L.append(f"| {t} | {r.off:+.3f} | {r.dfn:+.3f} | {r.net:+.3f} | {r.pass_epa:+.3f} | {r.run_epa:+.3f} | {r.allowed_pass_epa:+.3f} | {r.allowed_run_epa:+.3f} | {r.pass_rate:.2f} | {r.neutral_pass:.2f} | {100*r['sack']:.1f} | {r.plays:.1f} |")
L+=["\n## QBs (>=60 dropbacks)\n","| QB | team | G | dropbacks | EPA/db | CPOE | sack% | INT% |","|---|---|---|---|---|---|---|---|"]
for r in qc.itertuples(): L.append(f"| {r.passer_player_name} | {r.posteam} | {r.g} | {int(r.db)} | {r.epa_db:+.3f} | {r.cpoe:+.1f} | {100*r.sack:.1f} | {100*r.inte:.1f} |")
L+=[f"\n## Injury report week {lw}: Out/Doubtful (key positions)\n"]
for t,x in imp[imp.report_status.isin(['Out','Doubtful'])].groupby('team'): L.append(f"**{t}**: "+", ".join(f"{r.full_name} ({r.position}, {r.report_status})" for r in x.itertuples()))
open('docs/KNOWLEDGE_NFL.md','w').write("\n".join(L)+"\n");json.dump(dict(week=int(last),teams=snap.round(4).reset_index().to_dict('records'),qbs=qc.round(4).to_dict('records')),open('wp/nfl_knowledge.json','w'),indent=1)
print("\n".join(L[:34]));print("\n".join(L[36:70]))
# --- Part 2 test
ewma={};qst={};feat=[]
A=.2;PRIOR_CARRY=.5;QK=150  # qb shrink dropbacks
# season-end carry
season_end={}
TGi=TG.set_index(['game_id','team'])
qby=qg.set_index(['game_id','posteam'])
qa={}  # qb id -> [epa_sum, db_sum] cumulative
recent=defaultdict=None
from collections import defaultdict,deque
rec=defaultdict(lambda:deque(maxlen=4));szn=defaultdict(list)
lastseason=None;off_s={};def_s={};pace_s={}
out=[]
Gs=G.sort_values(['season','week','gameday']).reset_index(drop=True)
for r in Gs.itertuples():
    if lastseason!=r.season:
        # carry-over
        for t in list(off_s): off_s[t]=PRIOR_CARRY*off_s[t];def_s[t]=PRIOR_CARRY*def_s[t]
        szn=defaultdict(list);lastseason=r.season
    hq,aq=r.home_qb_id,r.away_qb_id
    def qq(i):
        e,n=qa.get(i,(0.0,0));return (e)/(n+QK)   # shrink toward 0 (league avg), epa per dropback
    ht,at=r.home_team,r.away_team
    f=dict(game_id=r.game_id,season=r.season,week=r.week,ratinh=off_s.get(ht,0)-def_s.get(ht,0),ratina=off_s.get(at,0)-def_s.get(at,0),
      qbh=qq(hq),qba=qq(aq),qbnh=qa.get(hq,(0,0))[1],qbna=qa.get(aq,(0,0))[1],
      formh=(np.mean(rec[(ht,'o')])-np.mean(rec[(ht,'d')])) if len(rec[(ht,'o')])>=3 else np.nan,forma=(np.mean(rec[(at,'o')])-np.mean(rec[(at,'d')])) if len(rec[(at,'o')])>=3 else np.nan,
      seasnh=(np.mean(szn[(ht,'o')])-np.mean(szn[(ht,'d')])) if len(szn[(ht,'o')])>=3 else np.nan,seasna=(np.mean(szn[(at,'o')])-np.mean(szn[(at,'d')])) if len(szn[(at,'o')])>=3 else np.nan,
      paceh=pace_s.get(ht,np.nan),pacea=pace_s.get(at,np.nan),
      spread=r.spread_line,total=r.total_line,result=r.result,tot=r.total,div=r.div_game,hq=hq,aq=aq)
    out.append(f)
    for side,t,o in (('h',ht,at),('a',at,ht)):
        k=(r.game_id,t);ko=(r.game_id,o)
        if k in TGi.index and not np.isnan(TGi.loc[k].off_epp) :
            x=TGi.loc[k]; oe=x.off_epp; de=TGi.loc[ko].off_epp if ko in TGi.index else np.nan
            if np.isnan(de): continue
            off_s[t]=(1-A)*off_s[t]+A*oe if t in off_s else oe
            def_s[t]=(1-A)*def_s[t]+A*de if t in def_s else de
            rec[(t,'o')].append(oe);rec[(t,'d')].append(de);szn[(t,'o')].append(oe);szn[(t,'d')].append(de)
            pace_s[t]=(0.8*pace_s[t]+0.2*(x.off_plays+TGi.loc[ko].off_plays)) if t in pace_s else x.off_plays+TGi.loc[ko].off_plays
    for gq in qby.loc[[r.game_id]].itertuples() if r.game_id in qby.index.get_level_values(0) else []:
        pass
    sub=qg[qg.game_id==r.game_id]
    for s in sub.itertuples():
        e,n=qa.get(s.passer_player_id,(0.0,0));qa[s.passer_player_id]=(e+s.epa,n+s.db)
F=pd.DataFrame(out).dropna(subset=['spread','ratinh','ratina'])
F['resid']=F.result-F.spread;F['tres']=F.tot-F.total
F['rd']=F.ratinh-F.ratina;F['qd']=(F.qbh-F.qba)*35   # pts per game from QB epa/db * dropbacks
F['fd']=(F.formh-F.forma);F['sd']=F.seasnh-F.seasna
F=F[F.week>=4]
tr=F[F.season<=2022];te=F[F.season>=2023]
print('games train',len(tr),'test',len(te))
print('spread MAE test %.3f; SD of resid %.3f'%(te.resid.abs().mean(),te.resid.std()))
import numpy.linalg as la
def ols(cols,a,b,tgt='resid'):
    A_=a.dropna(subset=cols+[tgt]);B_=b.dropna(subset=cols+[tgt])
    X=np.c_[np.ones(len(A_)),A_[cols].values];beta=la.lstsq(X,A_[tgt].values,rcond=None)[0]
    pb_=np.c_[np.ones(len(B_)),B_[cols].values]@beta
    e0=(B_[tgt]-A_[tgt].mean())**2;e1=(B_[tgt]-pb_)**2;d=(e0-e1).values
    rng=np.random.default_rng(2);bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(' %-22s beta %s | OOT MSE gain vs mean %.3f (CI %.3f..%.3f) n=%d'%(','.join(cols),np.round(beta[1:],3),d.mean(),*np.percentile(bs,[2.5,97.5]),len(d)))
print('Margin residual (result - spread):')
for cs in (['rd'],['qd'],['fd'],['sd'],['rd','qd'],['rd','qd','fd']): ols(cs,tr,te)
print('Total residual (total - total_line): pace/efficiency')
F['ps']=F.paceh+F.pacea;F['os']=F.ratinh+F.ratina
tr=F[F.season<=2022];te=F[F.season>=2023]
for cs in (['ps'],['os'],['ps','os']): ols(cs,tr,te,'tres')
# QB change: starter not the previous game's starter
print('Starting-QB experience: starter with <150 prior dropbacks (new/rookie/backup) residual vs spread')
for lab,m in (('home QB <150 db',F.qbnh<150),('away QB <150 db',F.qbna<150)):
    s=F[m&(F.season>=2021)];print(' %s n=%d mean resid %+.2f +- %.2f (home pts vs spread)'%(lab,len(s),s.resid.mean(),s.resid.std()/len(s)**.5))
