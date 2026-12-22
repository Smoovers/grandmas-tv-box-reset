"""NHL goalie effect. Usage: nhl_goalie_learn.py <schedule dir> <goalies.json>
GUESSES (written before looking, 2026-12-22 cycle 6):
1. Goalie save% is mostly luck: split-half (odd vs even starts) correlation of a goalie's SV% ~0.15-0.25 (weak, regress ~80% to mean).
2. A +.010 prior-SV% goalie edge is worth ~+2 pts win prob, but adds <0.002 log loss out-of-time beyond Elo (CI crosses 0).
3. Backup goalie starting (not the team's usual starter) costs ~3-4 pts win% vs Elo, mostly on back-to-backs; second night of B2B is where backups play.
4. Elo shrunk toward 50% (coef ~0.73 from cycle 2) validated on a later split beats raw Elo by ~0.002 ll.
5. Backup starts happen ~20% of games, ~50% of them on B2B second nights.
"""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D,GJ=sys.argv[1],sys.argv[2]
G={int(k):v for k,v in json.load(open(GJ)).items() if v}
S=pd.concat([pd.read_parquet(f"{D}/ns{y}.parquet",columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in range(2022,2028)])
S=S[S.game_type=="R"].drop_duplicates("game_id").dropna(subset=["home_score","away_score"]).copy(); S["game_date"]=pd.to_datetime(S.game_date)
S=S.sort_values(["game_date","game_id"]).reset_index(drop=True); S["m"]=S.home_score-S.away_score; S["y"]=(S.m>0).astype(int)
last={}; elo={}; K=6; HFA=35; prev=None; R=[]
gs={}; team_recent={}  # goalie -> [saves,shots]; team -> list of starter ids
L0=0.905; KS=600
def sv(p): s=gs.get(p,[0,0]); return (s[0]+L0*KS)/(s[1]+KS)
split={}  # goalie -> list of (saves,shots) per start in order
for r in S.itertuples():
    h,a=r.home_team_abbr,r.away_team_abbr
    rh=(r.game_date-last[h]).days if h in last else 5; ra=(r.game_date-last[a]).days if a in last else 5
    if prev is not None and r.season!=prev:
        for k in elo: elo[k]=1500+0.6*(elo[k]-1500)
    prev=r.season
    eh,ea=elo.get(h,1500),elo.get(a,1500)
    row=dict(edif=eh-ea,b2bh=int(rh==1),b2ba=int(ra==1),gd=np.nan,bkh=np.nan,bka=np.nan)
    g=G.get(r.game_id)
    if g:
        st={x[0]:x for x in g if x[4]}
        if "home" in st and "away" in st:
            ph,pa=st["home"][1],st["away"][1]
            row["gd"]=sv(ph)-sv(pa)
            for side,t,p in (("h",h,ph),("a",a,pa)):
                rec=team_recent.get(t,[])[-15:]
                row["bk"+side]=int(len(rec)>=8 and rec.count(p)/len(rec)<0.3 and max(set(rec),key=rec.count)!=p)
            for t,p,x in ((h,ph,st["home"]),(a,pa,st["away"])):
                team_recent.setdefault(t,[]).append(p)
                if x[2] is not None and x[3] is not None:
                    s=gs.setdefault(p,[0,0]); s[0]+=x[2]-x[3]; s[1]+=x[2]; split.setdefault(p,[]).append((x[2]-x[3],x[2]))
    pw=1/(1+10**(-(eh-ea+HFA)/400)); res=1.0 if r.m>0 else 0.0
    d=K*(res-pw)*np.log(abs(r.m)+1.5); elo[h]=eh+d; elo[a]=ea-d; last[h]=last[a]=r.game_date
    R.append(row)
S=pd.concat([S,pd.DataFrame(R)],axis=1)
# G1 split-half reliability
a=[];b=[]
for p,l in split.items():
    if len(l)>=30:
        o=np.array(l[0::2]).sum(0); e=np.array(l[1::2]).sum(0); a.append(o[0]/o[1]); b.append(e[0]/e[1])
print(f"G1 goalies>=30 starts {len(a)}  split-half SV% corr {np.corrcoef(a,b)[0,1]:+.3f}  SD of SV% {np.std(a):.4f}")
T=S.dropna(subset=["gd"]).copy(); print("games with both starters",len(T),"of",(S.season>=2025).sum())
print("G5 backup share home/away:",T.bkh.mean().round(3),T.bka.mean().round(3)," backup | B2B2nd: home",T[T.b2bh==1].bkh.mean().round(3),"vs rested",T[T.b2bh==0].bkh.mean().round(3))
def ll(p,y): p=np.clip(p,1e-4,1-1e-4); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
tr=T[T.season==2025]; te=T[T.season>=2026]; print("train",len(tr),"test",len(te))
Xs={"elo":["edif"],"elo+gd":["edif","gd"],"elo+backup":["edif","bkh","bka"],"elo+gd+backup":["edif","gd","bkh","bka"]}
def X(d,c):
    z=d[c].copy(); z["edif"]=z["edif"]/100
    if "gd" in c: z["gd"]=z["gd"]*100
    return z.values
P={}
base=np.full(len(te),tr.y.mean()); P["base"]=base
for n,c in Xs.items():
    m=LogisticRegression(C=100).fit(X(tr,c),tr.y); P[n]=m.predict_proba(X(te,c))[:,1]; print(f" {n:14s} coefs {np.round(m.coef_[0],3)}")
# raw (unshrunk) Elo
P["elo_raw"]=(1/(1+10**(-(te.edif+HFA)/400))).values
y=te.y.values; rng=np.random.default_rng(0); idx=[rng.integers(0,len(te),len(te)) for _ in range(1000)]
print("OOT log loss:",{k:round(ll(v,y),4) for k,v in P.items()})
for k in ["elo+gd","elo+backup","elo+gd+backup","base"]:
    d=[ll(P["elo"][i],y[i])-ll(P[k][i],y[i]) for i in idx]; print(f" gain vs elo-shrunk [{k}] {ll(P['elo'],y)-ll(P[k],y):+.4f} CI {np.percentile(d,2.5):+.4f}..{np.percentile(d,97.5):+.4f}")
d=[ll(P["elo_raw"][i],y[i])-ll(P["elo"][i],y[i]) for i in idx]; print(f" shrunk-Elo gain over raw Elo {ll(P['elo_raw'],y)-ll(P['elo'],y):+.4f} CI {np.percentile(d,2.5):+.4f}..{np.percentile(d,97.5):+.4f}")
# G3 backup effect vs Elo (shrunk)
tt=te.assign(p=P["elo"])
for nm,c in [("home backup",tt.bkh==1),("away backup",tt.bka==1),("home B2B",tt.b2bh==1),("away B2B",tt.b2ba==1)]:
    g=tt[c]; print(f" {nm:12s} n={len(g):4d} home win {g.y.mean():.3f} vs elo {g.p.mean():.3f} diff {g.y.mean()-g.p.mean():+.3f} se {np.sqrt(.25/max(len(g),1)):.3f}")
# goalie edge buckets
tt["b"]=pd.qcut(tt.gd,5,duplicates="drop")
print(tt.groupby("b",observed=True).agg(n=("y","size"),act=("y","mean"),elo=("p","mean")).assign(diff=lambda x:x.act-x.elo).round(3))
