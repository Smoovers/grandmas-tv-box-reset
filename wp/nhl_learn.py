"""NHL learn-the-game. Usage: nhl_learn.py <dir with ns20XX.parquet> [nhl_raw.json]
Guesses written before looking (see docs/EXPERIMENT_LOG.md 2026-12-22 hockey)."""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D=sys.argv[1]
S=pd.concat([pd.read_parquet(f"{D}/ns{y}.parquet",columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in range(2022,2028)])
S=S[S.game_type=="R"].drop_duplicates("game_id").copy(); S["game_date"]=pd.to_datetime(S.game_date)
S=S.dropna(subset=["home_score","away_score"]).sort_values(["game_date","game_id"]).reset_index(drop=True)
S["m"]=S.home_score-S.away_score; S["y"]=(S.m>0).astype(int); S["tot"]=S.home_score+S.away_score
print("games",len(S),S.game_date.min().date(),S.game_date.max().date())
# G1 home win by season, G5 totals
print("G1/G5 by season: n, home win%, total goals, 1-goal games%")
for s,g in S.groupby("season"): print(f" {s} {len(g)} {g.y.mean():.3f} {g.tot.mean():.2f} {(g.m.abs()==1).mean():.3f}")
# rest + Elo sequential
last={}; elo={}; K=6; HFA=35; rows=[]; prev=None
for r in S.itertuples():
    h,a=r.home_team_abbr,r.away_team_abbr
    rh=(r.game_date-last[h]).days if h in last else 5; ra=(r.game_date-last[a]).days if a in last else 5
    if prev is not None and r.season!=prev:
        for k in elo: elo[k]=1500+0.6*(elo[k]-1500)
    prev=r.season
    eh,ea=elo.get(h,1500),elo.get(a,1500); rows.append((eh-ea,min(rh,4),min(ra,4)))
    pw=1/(1+10**(-(eh-ea+HFA)/400)); res=1.0 if r.m>0 else 0.0
    d=K*(res-pw)*np.log(abs(r.m)+1.5); elo[h]=eh+d; elo[a]=ea-d; last[h]=last[a]=r.game_date
S[["edif","rh","ra"]]=rows; S["b2bh"]=(S.rh==1).astype(int); S["b2ba"]=(S.ra==1).astype(int)
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
tr=S[S.season<=2025]; te=S[S.season>=2026]
# G2 b2b raw + vs Elo-expected
pe=1/(1+10**(-(te.edif+HFA)/400)); T=te.assign(pe=pe)
print("G2 test seasons (2026+): n, home win actual, Elo-expected")
for name,c in [("home B2B,away rested",(T.b2bh==1)&(T.b2ba==0)),("away B2B,home rested",(T.b2bh==0)&(T.b2ba==1)),("both B2B",(T.b2bh==1)&(T.b2ba==1)),("neither",(T.b2bh==0)&(T.b2ba==0))]:
    g=T[c]; print(f" {name:22s} n={len(g):4d} act {g.y.mean():.3f} elo {g.pe.mean():.3f} diff {g.y.mean()-g.pe.mean():+.3f} se {np.sqrt(g.y.mean()*(1-g.y.mean())/max(len(g),1)):.3f}")
# all-seasons pooled B2B effect via logistic (train/test)
X=lambda d: np.c_[d.edif/100,d.b2bh,d.b2ba]
base=tr.y.mean(); print(f"G3 test n={len(te)} base-rate ll {ll(np.full(len(te),base),te.y):.4f}")
lr0=LogisticRegression(C=100).fit(X(tr)[:,:1],tr.y); p0=lr0.predict_proba(X(te)[:,:1])[:,1]
lr1=LogisticRegression(C=100).fit(X(tr),tr.y); p1=lr1.predict_proba(X(te))[:,1]
print(f" Elo ll {ll(p0,te.y):.4f}  Elo+B2B ll {ll(p1,te.y):.4f}  coefs elo {lr1.coef_[0][0]:.3f} b2bh {lr1.coef_[0][1]:.3f} b2ba {lr1.coef_[0][2]:.3f}")
rng=np.random.default_rng(0); idx=[rng.integers(0,len(te),len(te)) for _ in range(500)]
yy=te.y.values
d=[ll(p0[i],yy[i])-ll(np.full(len(i),base),yy[i]) for i in idx]; print(" Elo minus base ll CI",np.percentile(d,[2.5,97.5]).round(4))
d=[ll(p1[i],yy[i])-ll(p0[i],yy[i]) for i in idx]; print(" B2B added ll CI",np.percentile(d,[2.5,97.5]).round(4))
print(" Elo max win prob in test %.3f; share of games with fav >=65%%: %.3f"%(max(p0.max(),1-p0.min()),np.mean((p0>=.65)|(p0<=.35))))
for lo,hi in [(0,.4),(.4,.5),(.5,.6),(.6,1)]:
    m=(p0>=lo)&(p0<hi); print(f" Elo p in [{lo},{hi}) n={m.sum()} pred {p0[m].mean():.3f} act {yy[m].mean():.3f}")
# G4 lead holding
if len(sys.argv)>2:
    R=json.load(open(sys.argv[2])); rows=[]
    for gid,v in R.items():
        if not v: continue
        ls=v["ls"]; reg=[x for x in ls if x[1]=="REG"]
        if len(reg)<3: continue
        h=[x[2] for x in reg]; a=[x[3] for x in reg]; rows.append((int(gid),h[0]-a[0],sum(h[:2])-sum(a[:2]),sum(h)-sum(a),any(x[1]!="REG" for x in ls)))
    L=pd.DataFrame(rows,columns=["gid","d1","d2","d3","ot"]).merge(S[["game_id","m","y"]],left_on="gid",right_on="game_id")
    L["final_home_win"]=L.y
    print("G4 lead holding (games",len(L),")")
    for col,lab in [("d1","after P1"),("d2","after P2")]:
        for k in [1,2,3]:
            g=L[L[col]==k]; g2=L[L[col]==-k]
            n=len(g)+len(g2); w=(g.y.sum()+(1-g2.y).sum())
            if n: print(f" leader by {k} {lab}: n={n} wins {w/n:.3f}")
    reg=L[L.d3!=0]; print(" tied after 3 -> OT/SO share of all games %.3f"%(L.d3==0).mean())
