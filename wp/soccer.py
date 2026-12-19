"""Soccer in-play model: Poisson goals with a minute profile (from goal-timing data), team strength from Elo on results
or, live, from the sportsbooks' pregame 3-way line. Validated on halftime states across 16 leagues."""
import glob, json, math, os, numpy as np, pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize
D="/home/claude/data/soccer"
def load_matches():
    rows=[]
    for f in sorted(glob.glob(D+"/*_*.json")):
        lg,season=os.path.basename(f)[:-5].split("_",1)
        for m in json.load(open(f)).get("matches",[]):
            sc=m.get("score") or {}
            if not isinstance(sc,dict): continue
            if not sc.get("ft") or not sc.get("ht"): continue
            rows.append((lg,season,m["date"],m["team1"],m["team2"],*sc["ht"],*sc["ft"]))
    df=pd.DataFrame(rows,columns=["lg","season","date","t1","t2","ht1","ht2","ft1","ft2"]); df["date"]=pd.to_datetime(df.date)
    return df.sort_values("date").reset_index(drop=True)
def minute_cdf():
    g=pd.read_csv(D+"/goalscorers.csv"); g=g[g.own_goal.astype(str).str.upper()!="NA"]
    m=pd.to_numeric(g.minute,errors="coerce").dropna().clip(1,90).astype(int); c=np.bincount(m,minlength=91)[1:].astype(float)
    return (np.cumsum(c)/c.sum())      # F[m-1] = share of goals scored by minute m
F=None
def share_left(minute):
    global F
    if F is None: F=minute_cdf()
    m=int(min(max(minute,0),90)); return 1.0 if m<=0 else float(1-F[m-1])
def probs(l1,l2,minute,g1,g2,cap=12):
    f=share_left(minute); a,b=l1*f,l2*f; k=np.arange(cap+1); pa,pb=poisson.pmf(k,a),poisson.pmf(k,b)
    M=np.outer(pa,pb); diff=(g1-g2)+k[:,None]-k[None,:]
    return float(M[diff>0].sum()),float(M[diff==0].sum()),float(M[diff<0].sum())
def solve_lambdas(pH,pD,pA):
    def loss(x):
        a,b=math.exp(x[0]),math.exp(x[1]); h,d,aw=probs(a,b,0,0,0); return (h-pH)**2+(d-pD)**2+(aw-pA)**2
    r=minimize(loss,[0.3,0.0],method="Nelder-Mead",options={"xatol":1e-4,"fatol":1e-10}); return math.exp(r.x[0]),math.exp(r.x[1])
def run():
    df=load_matches(); print("matches",len(df),"leagues",df.lg.nunique(),"seasons",df.season.nunique(),df.date.min().date(),df.date.max().date())
    print(df.groupby("lg").size().sort_values(ascending=False).to_dict())
    # Elo through time -> pre-match diff
    E={}; H=60.0; K=18.0; diffs=[]
    for r in df.itertuples():
        a=E.get((r.lg,r.t1),1500.0); b=E.get((r.lg,r.t2),1500.0); d=(a+H-b)/400; diffs.append(d)
        exp1=1/(1+10**(-d)); gd=r.ft1-r.ft2; res=1.0 if gd>0 else 0.5 if gd==0 else 0.0
        mult=1+0.5*min(abs(gd),3)**0.6; E[(r.lg,r.t1)]=a+K*mult*(res-exp1); E[(r.lg,r.t2)]=b-K*mult*(res-exp1)
    df["d"]=diffs
    # fit goal rates on pre-test years: log lam = a + c*d  (home), a2 - c*d (away)
    cut=pd.Timestamp("2022-07-01"); tr=df[(df.date<cut)&(df.date>"2012-07-01")]; te=df[df.date>=cut]
    def nll(x):
        a1,a2,c=x; l1=np.exp(a1+c*tr.d); l2=np.exp(a2-c*tr.d); return -(poisson.logpmf(tr.ft1,l1)+poisson.logpmf(tr.ft2,l2)).sum()
    x=minimize(nll,[0.3,0.0,0.5],method="Nelder-Mead").x; a1,a2,c=x; print("fit a1 %.3f a2 %.3f c %.3f"%(a1,a2,c))
    def outcomes(d,minute,g1,g2):
        l1,l2=math.exp(a1+c*d),math.exp(a2-c*d); return probs(l1,l2,minute,g1,g2)
    te=te.copy(); y=np.where(te.ft1>te.ft2,0,np.where(te.ft1==te.ft2,1,2))
    P_pre=np.array([outcomes(d,0,0,0) for d in te.d]); P_ht=np.array([outcomes(d,45,h1,h2) for d,h1,h2 in zip(te.d,te.ht1,te.ht2)])
    ll=lambda P:-np.log(np.clip(P[np.arange(len(y)),y],1e-6,1)).mean()
    # baseline: halftime-score-only frequencies from the training period
    trh=tr.assign(hd=(tr.ht1-tr.ht2).clip(-3,3)); trh["y"]=np.where(trh.ft1>trh.ft2,0,np.where(trh.ft1==trh.ft2,1,2)); tab=pd.crosstab(trh.hd,trh.y,normalize="index")
    P_b=np.array([tab.loc[min(max(h1-h2,-3),3)].values for h1,h2 in zip(te.ht1,te.ht2)])
    print(f"test matches {len(te)} ({te.date.min().date()}..{te.date.max().date()})")
    print(f"3-way log loss at halftime: model {ll(P_ht):.4f} | HT score only {ll(P_b):.4f} | pre-match Elo only {ll(P_pre):.4f} | uniform {math.log(3):.4f}")
    for k,nm in enumerate(["home","draw","away"]):
        p=P_ht[:,k]; yy=(y==k).astype(int); bins=np.digitize(p,[.1,.2,.3,.4,.5,.6,.7,.8,.9]); gap=max(abs(p[bins==b].mean()-yy[bins==b].mean()) for b in range(10) if (bins==b).sum()>100)
        print(f"  calibration {nm}: worst bucket gap {gap*100:.1f} pts")
    json.dump(dict(a1=a1,a2=a2,c=c,F=[round(float(v),5) for v in minute_cdf()],elo={f"{k[0]}|{k[1]}":round(v,1) for k,v in E.items()},H=H),open("soccer_model.json","w"))
    print("saved soccer_model.json; teams rated:",len(E))
if __name__=="__main__": run()
