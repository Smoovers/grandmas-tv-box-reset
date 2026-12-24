"""NHL goal types (ev/pp/sh) from data/nhl_goals.json.gz, 3,224 reg-season games 2024-25..2026-27.
Guesses written BEFORE running:
1. PP goals are 18-24% of all goals; SH goals 1.5-4%.
2. Home teams score no more PP goals per game than away teams (diff within 0.03/game); home edge is at even strength.
3. PP goal share is highest in P2 (long change, more penalties) vs P1/P3 by >=1.5 pts.
4. Team PP goals/game persist only weakly within a season (1st-half vs 2nd-half team corr <0.25); team EV goal diff/game persists more (>=0.30).
5. Per-game PP goals are overdispersed vs Poisson (var/mean >1.0 ... penalties cluster) -- unclear, <=1.05.
Market baseline: none logged (NHL prop/special prices not in repo); truth = results. python3 -I wp/nhl_learn12.py"""
import gzip,json,numpy as np,collections
D=json.load(gzip.open("data/nhl_goals.json.gz"))
rows=[];T=collections.defaultdict(list)
n=0;cnt=collections.Counter();pc=collections.defaultdict(collections.Counter);hp=ap=he=ae=0;pg=[]
for gid,g in sorted(D.items()):
    ppg=0
    for p,ph,t,h,a,typ,_,_ in g["goals"]:
        if ph!="REG":continue
        cnt[typ]+=1;pc[p][typ]+=1;ppg+=typ=="pp"
    pg.append(ppg)
    # goal tuple: [period, phase, sec, homeScore, awayScore, type, ..]; scoring side from score change
    hs=as_=0
    for p,ph,t,h,a,typ,_,_ in g["goals"]:
        if ph!="REG":continue
        side="h" if h>hs else "a";hs,as_=h,a
        if typ=="pp": hp+=side=="h";ap+=side=="a"
        elif typ=="ev": he+=side=="h";ae+=side=="a"
    n+=1
tot=sum(cnt.values());print("games",n,"goals",tot,{k:round(v/tot,3) for k,v in cnt.items()})
print("G2 PP goals/game home",round(hp/n,3),"away",round(ap/n,3),"| EV home",round(he/n,3),"away",round(ae/n,3))
for p in (1,2,3):
    c=pc[p];s=sum(c.values());print("G3 P%d"%p,"n",s,"pp share",round(c["pp"]/s,3),"sh",round(c["sh"]/s,3))
pg=np.array(pg);print("G5 PP goals/game mean",pg.mean().round(3),"var/mean",(pg.var()/pg.mean()).round(3))
# G4 team persistence: split each team-season games by date order (gid sorted ~ chronological within season)
S=collections.defaultdict(list)
for gid,g in sorted(D.items()):
    hs=as_=0;f={"h":[0,0,0],"a":[0,0,0]}  # pp for, ev for, ev against
    for p,ph,t,h,a,typ,_,_ in g["goals"]:
        if ph!="REG":continue
        side="h" if h>hs else "a";hs,as_=h,a;o="a" if side=="h" else "h"
        if typ=="pp":f[side][0]+=1
        elif typ=="ev":f[side][1]+=1;f[o][2]+=1
    S[(g["season"],g["home"])].append(f["h"]);S[(g["season"],g["away"])].append(f["a"])
A=[];B=[];C=[];E=[]
for k,v in S.items():
    if len(v)<30:continue
    v=np.array(v);m=len(v)//2
    A.append(v[:m,0].mean());B.append(v[m:,0].mean());C.append((v[:m,1]-v[:m,2]).mean());E.append((v[m:,1]-v[m:,2]).mean())
print("G4 team-seasons",len(A),"corr PP/g 1H vs 2H",np.corrcoef(A,B)[0,1].round(3),"| EV goal diff/g 1H vs 2H",np.corrcoef(C,E)[0,1].round(3))
# bootstrap CI over team-seasons
rng=np.random.default_rng(0);A,B,C,E=map(np.array,(A,B,C,E));r1=[];r2=[]
for _ in range(2000):
    i=rng.integers(0,len(A),len(A));r1.append(np.corrcoef(A[i],B[i])[0,1]);r2.append(np.corrcoef(C[i],E[i])[0,1])
print("CI pp",np.percentile(r1,[2.5,97.5]).round(3),"CI ev",np.percentile(r2,[2.5,97.5]).round(3))
