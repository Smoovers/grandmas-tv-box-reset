"""'One lock' recipe on soccer (closing 1X2, ROI) and NBA (closing spread -> implied win prob, no moneyline history so no ROI). Mismatch = record gap. Paper research.
Usage: python3 -I wp/lock_other.py <dir with nba s20XX/p20XX parquet>"""
import sys,json,numpy as np,pandas as pd
from scipy.stats import norm
rng=np.random.default_rng(0);R={}
def bs(v): 
    v=np.asarray(v,float);b=[rng.choice(v,len(v)).mean() for _ in range(2000)];return [round(float(x),3) for x in(v.mean(),np.percentile(b,2.5),np.percentile(b,97.5))]
# soccer
d=pd.read_csv("data/fd_full.csv.gz",low_memory=False,parse_dates=["Date"]);
for c in("FTHG","FTAG"): d[c]=pd.to_numeric(d[c],errors="coerce")
d=d.dropna(subset=["FTHG","FTAG","Date","HomeTeam"]);O=np.full((len(d),3),np.nan)
for cs in[("PSCH","PSCD","PSCA"),("AvgCH","AvgCD","AvgCA"),("B365CH","B365CD","B365CA")]:
    if all(c in d for c in cs):
        x=d[list(cs)].apply(pd.to_numeric,errors="coerce").values;ok=np.isnan(O[:,0])&~np.isnan(x).any(1)&(x[:,0]>1);O[ok]=x[ok]
d[["oh","od","oa"]]=O;d["s"]=d.Date.dt.year-(d.Date.dt.month<7);d["gid"]=np.arange(len(d))
L=pd.concat([pd.DataFrame(dict(gid=d.gid,Div=d.Div,s=d.s,Date=d.Date,team=d[a],home=h,m=(d.FTHG-d.FTAG)*(1 if h else -1),o=d["oh" if h else "oa"],inv=(1/d.oh+1/d.od+1/d.oa))) for a,h in(("HomeTeam",1),("AwayTeam",0))])
L["pts"]=np.where(L.m>0,3,np.where(L.m==0,1,0));L=L.sort_values(["Div","s","team","Date"]);k=L.groupby(["Div","s","team"]);L["ppg"]=k.pts.transform(lambda x:x.shift(1).expanding().mean());L["n"]=k.cumcount()
o=L[["gid","home","ppg"]].copy();o["home"]=1-o.home;L=L.merge(o.rename(columns={"ppg":"oppg"}),on=["gid","home"]);L=L[L.o.notna()];L["fair"]=(1/L.o)/L.inv;L["gap"]=L.ppg-L.oppg
L["win"]=(L.m>0)*1;L["ret"]=np.where(L.m>0,L.o-1,-1.);L["nl"]=(L.m>=0)*1;L["wk"]=L.Date.dt.to_period("W-SUN")
def rep(n,x): 
    r=dict(n=len(x),hit=round(x.win.mean(),3),mkt=round(x.fair.mean(),3),not_lose=round(x.nl.mean(),3),roi=bs(x.ret));R["soccer "+n]=r;print(n,r)
print("soccer",len(L)//2,L.Date.min().date(),L.Date.max().date())
A=L.loc[L.groupby("wk").fair.idxmax()];M=L[L.n>=8];B=M.loc[M.groupby("wk").gap.idxmax()]
for n,x in(("biggest fav of week",A),("biggest table mismatch of week",B)):
    rep(n,x);rep(n+" since 2023-07",x[x.Date>="2023-07-01"])
for lo,hi in((.6,.7),(.7,.8),(.8,1)): rep(f"every fav {lo}-{hi}",L[L.fair.between(lo,hi)])
X=M[(M.fair>=.6)];q=X.gap.quantile(.5);rep("fav>=.6 bigger mismatch half",X[X.gap>q]);rep("fav>=.6 smaller mismatch half",X[X.gap<=q])
# nba
D=sys.argv[1];S=[];
for y in range(2022,2028):
    s=pd.read_parquet(f"{D}/s{y}.parquet");p=pd.read_parquet(f"{D}/p{y}.parquet",columns=["game_id","home_team_spread","game_spread_available"])
    p=p[p.game_spread_available.fillna(False).astype(bool)].dropna(subset=["home_team_spread"]).groupby("game_id").home_team_spread.first().reset_index()
    S.append(s[["game_id","game_date","season","season_type","home_id","away_id","home_score","away_score","status_type_completed"]].merge(p,on="game_id"))
S=pd.concat(S);S=S[(S.season_type==2)&S.status_type_completed.fillna(False).astype(bool)].drop_duplicates("game_id");hs,as_=[pd.to_numeric(S[c]) for c in("home_score","away_score")]
S["hm"]=hs-as_;S["sp"]=S.home_team_spread;
if np.corrcoef(S.hm,S.sp)[0,1]<0: S["sp"]=-S.sp
sg=(S.hm-S.sp).std();print("nba",len(S),"sigma",round(sg,2))
T=pd.concat([pd.DataFrame(dict(gid=S.game_id,dt=pd.to_datetime(S.game_date),s=S.season,team=S[a],home=h,m=S.hm*(1 if h else -1),sp=S.sp*(1 if h else -1))) for a,h in(("home_id",1),("away_id",0))]).sort_values(["s","team","dt"])
T["win"]=(T.m>0)*1;k=T.groupby(["s","team"]);T["wp"]=k.win.transform(lambda x:x.shift(1).expanding().mean());T["n"]=k.cumcount();o=T[["gid","home","wp"]].copy();o["home"]=1-o.home;T=T.merge(o.rename(columns={"wp":"owp"}),on=["gid","home"]);T["gap"]=T.wp-T.owp;T["fair"]=norm.cdf(T.sp/sg);T["cov"]=T.m-T.sp
def rn(n,x): 
    r=dict(n=len(x),hit=round(x.win.mean(),3),mkt=round(x.fair.mean(),3),diff=bs(x.win-x.fair),margin_vs_spread=bs(x["cov"]));R["nba "+n]=r;print("nba",n,r)
rn("biggest fav of day",T.loc[T.groupby("dt").fair.idxmax()]);N=T[T.n>=10];rn("biggest record gap of day",N.loc[N.groupby("dt").gap.idxmax()]);rn("every fav, record gap>=.4",N[(N.gap>=.4)&(N.fair>.5)]);rn("every fav .7+",T[T.fair>=.7])
json.dump(R,open("data/lock_other_results.json","w"),indent=1,default=str)
