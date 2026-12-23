"""NBA late-game fouls / bonus / FT / 3-point selection. Usage: nba_foul_learn.py <dir with p20XX.parquet>  (file year = season end year; 2023=2022-23)
GUESSES written BEFORE running:
1. FT% in the last 2 min of games within 5 pts is HIGHER than the all-game FT% by 2-4 pts (good shooters get the ball / get fouled).
2. When the TRAILING team is already in the bonus (>=5 Q4 team fouls) at 3:00 left, the leader holds >=3 pts more than when not (lead 1-8, controlling lead size).
3. >=70% of games within 6 pts at 1:00 left see a trailing-team non-shooting foul in the last 60s.
4. 3-pt share of FGA in the last 3 min: trailing by 3-8 >=50%, leading by 3-8 <=40%.
5. Team foul counts (trailing-in-bonus flag) add <0.002 log loss to a lead-size + pregame-spread logistic OOT (train through 2024-25, test 2025-26+2026-27).
Games = regular season only."""
import sys,numpy as np,pandas as pd,statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
D=sys.argv[1];rng=np.random.default_rng(0)
cols=["game_id","season_type","home_score","away_score","qtr","end_game_seconds_remaining","game_play_number","team_id","home_team_id","away_team_id","home_team_spread","game_spread_available","is_foul","foul_class","team_fouls_period","is_free_throw","is_made_shot","text","is_field_goal","points_attempted","scoring_play","score_value","shooting_play","type_text"]
snaps=[];ft=[];fg=[];late=[]
for y in range(2023,2028):
    d=pd.read_parquet(f"{D}/p{y}.parquet",columns=cols);d=d[d.season_type==2].dropna(subset=["home_score","away_score","qtr","end_game_seconds_remaining"]).sort_values(["game_id","game_play_number"])
    fin=d.groupby("game_id")[["home_score","away_score"]].last();fin=fin[fin.home_score!=fin.away_score]
    sp=d[d.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first()
    d=d[d.game_id.isin(fin.index)].copy();d["lead_h"]=d.home_score-d.away_score
    d["hw"]=d.game_id.map((fin.home_score>fin.away_score).astype(int))
    q4=d[d.qtr==4]
    for rem in [180,60]:
        s=q4[q4.end_game_seconds_remaining>=rem].groupby("game_id").tail(1)
        # team fouls in Q4 by home / away up to snapshot
        f=q4[(q4.end_game_seconds_remaining>=rem)&(q4.is_foul==True)&(q4.foul_class!="offensive")]
        fh=f[f.team_id==f.home_team_id].groupby("game_id").team_fouls_period.max();fa=f[f.team_id==f.away_team_id].groupby("game_id").team_fouls_period.max()
        t=s[["game_id","lead_h","hw","home_score","away_score"]].set_index("game_id")
        t["fh"]=fh.reindex(t.index).fillna(0);t["fa"]=fa.reindex(t.index).fillna(0);t["spread"]=sp.reindex(t.index);t["snap"]=rem;t["sy"]=y
        # late non-shooting foul by trailing team in last 60s (after snapshot 60)
        if rem==60:
            L=q4.drop(columns=["lead_h"])[(q4.end_game_seconds_remaining<60)&(q4.is_foul==True)&(q4.foul_class.isin(["personal","loose_ball"]))].merge(t[["lead_h"]],left_on="game_id",right_index=True)
            tr_home=L.lead_h<0
            L["trail_foul"]=np.where(tr_home,L.team_id==L.home_team_id,L.team_id==L.away_team_id)
            late.append(pd.Series(L[L.trail_foul].groupby("game_id").size(),name="n").reindex(t.index).fillna(0).to_frame().join(t[["lead_h"]]).assign(sy=y))
        snaps.append(t.reset_index())
    # FT% last 2 min of close games vs all
    c=d.copy();last2=c[(c.qtr==4)&(c.end_game_seconds_remaining<=120)]
    a2=q4[q4.end_game_seconds_remaining>=120].groupby("game_id").tail(1).set_index("game_id");close=a2.index[(a2.lead_h.abs()<=5)]
    ftall=d[d.is_free_throw==True];ftl=last2[(last2.is_free_throw==True)&last2.game_id.isin(close)]
    ft.append(pd.DataFrame({"y":[y],"all_n":[len(ftall)],"all_m":[ftall.scoring_play.sum()],"l_n":[len(ftl)],"l_m":[ftl.scoring_play.sum()]}))
    # 3PA share last 3 min by state at 3:00
    s3=q4[q4.end_game_seconds_remaining>=180].groupby("game_id").tail(1).set_index("game_id")
    sh=q4[(q4.end_game_seconds_remaining<180)&(q4.is_field_goal==True)].copy()
    sh["lead_h"]=sh.game_id.map(s3.lead_h);sh=sh.dropna(subset=["lead_h"]);sh["is3"]=sh.text.str.contains("three point").astype(int)
    sh["mine"]=np.where(sh.team_id==sh.home_team_id,sh.lead_h,-sh.lead_h)
    fg.append(sh[["mine","is3"]])
S=pd.concat(snaps);S["test"]=(S.sy>=2026).astype(int)
def se(p,n):return (p*(1-p)/max(n,1))**.5
print("games",S.game_id.nunique())
T=pd.concat(ft);print("\n== G1 FT%");print(f"  all-game {T.all_m.sum()/T.all_n.sum()*100:.1f}% n={T.all_n.sum()}; last 2 min of games within 5: {T.l_m.sum()/T.l_n.sum()*100:.1f}% n={T.l_n.sum()} (+/-{se(T.l_m.sum()/T.l_n.sum(),T.l_n.sum())*100:.1f})")
for _,r in T.iterrows():print(f"   {int(r.y)}: all {r.all_m/r.all_n*100:.1f}% last2 {r.l_m/r.l_n*100:.1f}% (n={int(r.l_n)})")
print("\n== G2 trailing team in bonus at 3:00 (lead 1-8)")
s=S[(S.snap==180)&(S.lead_h!=0)&(S.lead_h.abs()<=8)].copy();s["al"]=s.lead_h.abs();lh=s.lead_h>0
s["lw"]=np.where(lh,s.hw,1-s.hw);s["trail_f"]=np.where(lh,s.fa,s.fh);s["lead_f"]=np.where(lh,s.fh,s.fa);s["trail_bonus"]=(s.trail_f>=5).astype(int);s["lead_bonus"]=(s.lead_f>=5).astype(int)
for tb in [0,1]:
    g=s[s.trail_bonus==tb];print(f"  trailing in bonus={tb}: leader holds {g.lw.mean()*100:.1f}% n={len(g)} (avg lead {g.al.mean():.2f})")
X=sm.add_constant(np.c_[s.al,s.trail_bonus,s.lead_bonus]);m=sm.Logit(s.lw,X).fit(disp=0);print("  logit coefs al, trail_bonus, lead_bonus:",m.params.iloc[1:].round(3).values,"se",m.bse.iloc[1:].round(3).values)
print("  by lead 1-3 / 4-8:")
for lo,hi in [(1,3),(4,8)]:
    for tb in [0,1]:
        g=s[(s.al>=lo)&(s.al<=hi)&(s.trail_bonus==tb)];print(f"    lead {lo}-{hi} trail_bonus={tb}: {g.lw.mean()*100:.1f}% n={len(g)} +/-{se(g.lw.mean(),len(g))*100:.1f}")
print("\n== G3 trailing-team non-shooting foul in last 60s, games within 6 at 1:00")
Lt=pd.concat(late);Lt=Lt[(Lt.lead_h.abs()<=6)&(Lt.lead_h!=0)];print(f"  n={len(Lt)} games: >=1 foul {(Lt.n>=1).mean()*100:.1f}%, >=2 {(Lt.n>=2).mean()*100:.1f}%")
for lo,hi in [(1,3),(4,6)]:
    g=Lt[(Lt.lead_h.abs()>=lo)&(Lt.lead_h.abs()<=hi)];print(f"   lead {lo}-{hi}: >=1 foul {(g.n>=1).mean()*100:.1f}% n={len(g)}")
print("\n== G4 3-pt share of FGA in last 3 min by own lead at 3:00")
F=pd.concat(fg)
for lo,hi,lab in [(-8,-3,'trail 3-8'),(-2,2,'within 2'),(3,8,'lead 3-8'),(9,99,'lead 9+'),(-99,-9,'trail 9+')]:
    g=F[(F.mine>=lo)&(F.mine<=hi)];print(f"  {lab}: 3PA share {g.is3.mean()*100:.1f}% (n={len(g)} shots)")
print("\n== G5 OOT: logistic on lead/sqrt(min) + signed spread vs + trailing-bonus/lead-bonus flags (lead 1-12); bootstrap over games")
for snap in [180,60]:
    s=S[(S.snap==snap)&(S.lead_h!=0)&(S.lead_h.abs()<=12)].dropna(subset=["spread"]).copy()
    sg=1 if np.corrcoef(s.spread,s.lead_h)[0,1]>0 else -1
    lh=s.lead_h>0;s["al"]=s.lead_h.abs();s["lw"]=np.where(lh,s.hw,1-s.hw);s["fav"]=np.where(lh,sg*s.spread,-sg*s.spread)
    s["tb"]=(np.where(lh,s.fa,s.fh)>=5).astype(int);s["lb"]=(np.where(lh,s.fh,s.fa)>=5).astype(int);s["x"]=s.al/np.sqrt(snap/60)
    A=["x","fav"];B=["x","fav","tb","lb"];tr=s[s.test==0];te=s[s.test==1]
    def fit(cols):
        m=LogisticRegression(C=1e6,max_iter=500).fit(tr[cols],tr.lw);return m.predict_proba(te[cols])[:,1],m
    pa,_=fit(A);pb,mb=fit(B);y=te.lw.values
    la=-(y*np.log(pa)+(1-y)*np.log(1-pa));lb=-(y*np.log(pb)+(1-y)*np.log(1-pb));dd=la-lb
    bs=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(2000)]
    print(f"  {snap//60}:{snap%60:02d} n_test={len(te)} gain from bonus flags {dd.mean():+.5f} CI [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}]  coefs {dict(zip(B,mb.coef_[0].round(3)))}")
