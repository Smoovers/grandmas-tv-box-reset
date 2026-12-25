"""Test of the 'one lock a week' recipe (monsterdotbet deck): one NFL moneyline per week, chosen by simple rules. Every season with moneylines in nflverse games.csv.
Prices are the closing moneyline incl. vig. Fair prob = no-vig. Reports record, expected wins, ROI with a week bootstrap, by era. Paper research. Usage: python3 -I wp/nfl_lock.py <games.csv>"""
import sys, json, numpy as np, pandas as pd
g = pd.read_csv(sys.argv[1], low_memory=False); rng = np.random.default_rng(0)
g = g[(g.game_type == "REG")].copy(); g["t"] = g.season*100+g.week
rows=[]
for h in (1,0):
    a,b=("home","away") if h else ("away","home")
    rows.append(pd.DataFrame(dict(game_id=g.game_id,season=g.season,week=g.week,t=g.t,team=g[a+"_team"],opp=g[b+"_team"],home=h,pf=g[a+"_score"],pa=g[b+"_score"],ml=g[a+"_moneyline"],oml=g[b+"_moneyline"],qb=g[a+"_qb_id"],sp=g.spread_line*(1 if h else -1))))
d=pd.concat(rows).sort_values(["team","t"]).reset_index(drop=True)
d["m"]=d.pf-d.pa; d["w"]=np.where(d.m.isna(),np.nan,(d.m>0)+.5*(d.m==0))
k=d.groupby(["team","season"])
d["wp"]=k.w.transform(lambda s:s.shift(1).expanding().mean()); d["pd"]=k.m.transform(lambda s:s.shift(1).expanding().mean()); d["n"]=k.cumcount()
# opponent on a non-usual QB: today's starter differs from the most common starter so far this season
def usual(s):
    out=[];c={}
    for q in s: out.append(max(c,key=c.get) if c else None); c[q]=c.get(q,0)+1
    return pd.Series(out,index=s.index)
d["uq"]=k.qb.transform(usual); d["qbout"]=((d.uq.notna())&(d.qb!=d.uq)&(d.n>=3)).astype(int)
o=d[["game_id","team","wp","pd","qbout"]].rename(columns={"team":"opp","wp":"owp","pd":"opd","qbout":"oqb"}); d=d.merge(o,on=["game_id","opp"])
imp=lambda m: np.where(m<0,-m/(-m+100),100/(m+100))
d["pi"]=imp(d.ml); d["fair"]=d.pi/(d.pi+imp(d.oml)); d["pay"]=np.where(d.ml<0,100/-d.ml,d.ml/100)
D=d[d.ml.notna()&d.oml.notna()].copy(); P=D[D.m.notna()].copy(); P["ret"]=np.where(P.m>0,P.pay,np.where(P.m==0,0,-1))
P["win"]=(P.m>0).astype(int); print("seasons",P.season.min(),P.season.max(),"games",len(P)//2)
P["gapw"]=P.wp-P.owp; P["gapd"]=P.pd-P.opd
def lock(mask,key):
    x=P[mask]; return x.loc[x.groupby("t")[key].idxmax()]
W=P.week>=4
S={"A biggest favorite of the week":lock(P.fair>0,"fair"),
"B best record vs worst record (wk4+)":lock(W,"gapw"),
"C biggest point-diff gap (wk4+)":lock(W,"gapd"),
"D point-diff gap, price cheaper than -300":lock(W&(P.ml>-300)&(P.fair>.5),"gapd"),
"E biggest fav, opponent on backup QB":lock(W&(P.oqb==1)&(P.qbout==0)&(P.fair>.5),"fair"),
"F biggest fav, cheaper than -300":lock((P.ml>-300),"fair")}
R={}
def summ(x):
    r=x.ret.values; b=[rng.choice(r,len(r)).mean() for _ in range(3000)]
    return dict(n=len(x),w=int(x.win.sum()),hit=round(x.win.mean(),3),mkt=round(x.fair.mean(),3),roi=round(r.mean(),3),ci=[round(np.percentile(b,2.5),3),round(np.percentile(b,97.5),3)])
for n,x in S.items():
    R[n]={"all":summ(x),"2006-15":summ(x[x.season<=2015]),"2016-26":summ(x[x.season>=2016]),"2026":summ(x[x.season==2026])}
    print(n); [print("   ",a,b) for a,b in R[n].items()]
print("ALL-BETS buckets (every fav, not one a week)")
F=P[P.fair>.5]
for lo,hi in((.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1)): 
    x=F[F.fair.between(lo,hi)]; R[f"fav {lo}-{hi}"]=summ(x); print("  ",lo,hi,summ(x))
x=F[W&(F.oqb==1)&(F.qbout==0)]; R["all favs vs backup QB"]=summ(x); print("all favs vs backup QB",summ(x))
x=F[W&(F.gapw>=.4)]; R["all favs, record gap>=.4"]=summ(x); print("record gap >=.4",summ(x))
# their picks
L=[(1,"BUF"),(2,"CAR"),(3,"SF"),(4,"SEA"),(5,"DET"),(6,"LA"),(7,"MIN"),(8,"BUF"),(9,"SF"),(10,"BUF"),(11,"BUF"),(12,"MIN"),(13,"DET"),(14,"CHI"),(15,"SEA")]
px=[-108,-133,-441,-317,-228,-578,-257,-167,-406,-382,-1150,-300,-225,-1233,-578]
print("THEIR PICKS vs data"); fr=[]
for (w,t),p in zip(L,px):
    q=P[(P.season==2026)&(P.week==w)&(P.team==t)]
    if len(q): q=q.iloc[0]; fr.append(q.fair); print(w,t,"v" if q.home else "@",q.opp,int(q.pf),int(q.pa),"claimed",p,"close",q.ml,"fair",round(q.fair,3))
    else: print(w,t,"no row")
pi=imp(np.array(px,float))/1.04; 
def pge(ps,k):
    a=np.array([1.]); 
    for p in ps: a=np.convolve(a,[1-p,p])
    return a[k:].sum()
print("expected wins from claimed prices",pi.sum(),"P(>=14)",pge(pi,14)); 
if len(fr)==15: print("closing fair exp",sum(fr),"P>=14",pge(fr,14)); 
# how often does a 15-week window of the dumb rule go 14-1 or better
for n in ("A biggest favorite of the week","B best record vs worst record (wk4+)"):
    v=S[n].sort_values("t").win.values; r=np.convolve(v,np.ones(15),"valid"); print(n,"share of 15-week windows >=14 wins",(r>=14).mean())
print("seasons weeks1-15, rule A:",S["A biggest favorite of the week"].query("week<=15").groupby("season").win.agg(["sum","count"]).T.to_string())
json.dump(R,open("data/nfl_lock_results.json","w"),indent=1,default=float)
U=D[D.m.isna()&(D.season==2026)&(D.week<=17)&(D.fair>.5)].sort_values(["week","fair"],ascending=[True,False])
print(U[["game_id","team","opp","home","ml","fair","wp","owp","pd","opd","oqb"]].round(2).to_string(index=False))
