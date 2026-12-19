"""Soccer model v2: team ratings & goal rates from full-time results since 2002 (11 leagues, engsoccerdata) + openfootball (16 leagues, 2010+, with halftime)."""
import json, re, math, difflib, unicodedata, glob, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
import soccer as S1
E2="/home/claude/data/soccer2"
CODE={"england":"en.1","germany":"de.1","spain":"es.1","italy":"it.1","holland":"nl.1","france":"fr.1","scotland":"sco.1","portugal":"pt.1","turkey":"tr.1","belgium":"be.1","greece":"gr.1"}
STOP={"fc","cf","afc","ac","as","ssc","sc","fk","sv","vfl","vfb","tsg","fsv","1","cd","ud","rcd","real","club","de","calcio","ss","us","sd","rc","og","aj","if","bk","sk","kv","krc","kaa","ksc","rsc"}
def norm(s):
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower(); s=re.sub(r"[^a-z0-9 ]"," ",s)
    t=[w for w in s.split() if w not in STOP]; return " ".join(t) if t else s.strip()
def load_engs():
    fr=[]
    for n,c in CODE.items():
        d=pd.read_csv(f"{E2}/{n}.csv",low_memory=False); d["date"]=pd.to_datetime(d.Date,errors="coerce"); d=d[(d.date>="2002-07-01")&(pd.to_numeric(d.tier,errors="coerce")==1)]
        fr.append(pd.DataFrame({"lg":c,"date":d.date,"t1":d.home,"t2":d.visitor,"ft1":d.hgoal,"ft2":d.vgoal,"src":"engs"}))
    return pd.concat(fr).dropna(subset=["ft1","ft2"])
def run():
    eg=load_engs(); of=S1.load_matches(); of["src"]="of"
    print("engsoccerdata top-flight FT matches since 2002:",len(eg),"| openfootball matches (HT):",len(of))
    # name map: openfootball name -> engs name (per league), by fuzzy match on normalised names
    mp={}
    for lg in CODE.values():
        en=sorted(set(eg[eg.lg==lg].t1)|set(eg[eg.lg==lg].t2)); nn={norm(x):x for x in en}
        for t in sorted(set(of[of.lg==lg].t1)|set(of[of.lg==lg].t2)):
            k=norm(t); best=difflib.get_close_matches(k,list(nn),n=1,cutoff=0.6)
            mp[(lg,t)]=nn[best[0]] if best else None
    miss=[k for k,v in mp.items() if v is None]; print("openfootball names unmapped:",len(miss),miss[:8])
    cut=pd.Timestamp("2022-07-01")
    of2=of[of.lg.isin(CODE.values())&(of.date>=cut)].copy()
    of2["t1"]=[mp.get((l,t)) or t for l,t,in zip(of2.lg,of2.t1)]; of2["t2"]=[mp.get((l,t)) or t for l,t in zip(of2.lg,of2.t2)]
    other=of[~of.lg.isin(CODE.values())].copy()
    allm=pd.concat([eg[eg.date<cut],of2,other],ignore_index=True)
    for c in ("ht1","ht2"):
        if c not in allm: allm[c]=np.nan
    allm=allm.sort_values("date").reset_index(drop=True)
    E={}; H=60.0; K=18.0; diffs=[]
    for r in allm.itertuples():
        a=E.get((r.lg,r.t1),1470.0); b=E.get((r.lg,r.t2),1470.0); d=(a+H-b)/400; diffs.append(d)
        exp1=1/(1+10**(-d)); gd=r.ft1-r.ft2; res=1.0 if gd>0 else 0.5 if gd==0 else 0.0; mult=1+0.5*min(abs(gd),3)**0.6
        E[(r.lg,r.t1)]=a+K*mult*(res-exp1); E[(r.lg,r.t2)]=b-K*mult*(res-exp1)
    allm["d"]=diffs; print("rated matches:",len(allm),"| seasons from",allm.date.min().date(),"| teams rated",len(E))
    tr=allm[(allm.date<cut)&(allm.date>"2003-07-01")]; te=allm[(allm.date>=cut)&allm.ht1.notna()].copy()
    def nll(x):
        a1,a2,c=x; return -(poisson.logpmf(tr.ft1,np.exp(a1+c*tr.d))+poisson.logpmf(tr.ft2,np.exp(a2-c*tr.d))).sum()
    a1,a2,c=minimize(nll,[0.3,0.0,0.5],method="Nelder-Mead").x; print("fit on %d matches: a1 %.3f a2 %.3f c %.3f"%(len(tr),a1,a2,c))
    y=np.where(te.ft1>te.ft2,0,np.where(te.ft1==te.ft2,1,2))
    ll=lambda P:-np.log(np.clip(P[np.arange(len(y)),y],1e-6,1)).mean()
    out=lambda d,m,g1,g2:S1.probs(math.exp(a1+c*d),math.exp(a2-c*d),m,g1,g2)
    P_pre=np.array([out(d,0,0,0) for d in te.d]); P_ht=np.array([out(d,45,h1,h2) for d,h1,h2 in zip(te.d,te.ht1,te.ht2)])
    old=S1.load_matches(); oh=old[old.date<cut]; oh=oh.assign(hd=(oh.ht1-oh.ht2).clip(-3,3),y=np.where(oh.ft1>oh.ft2,0,np.where(oh.ft1==oh.ft2,1,2))); tab=pd.crosstab(oh.hd,oh.y,normalize="index")
    P_b=np.array([tab.loc[min(max(int(h1-h2),-3),3)].values for h1,h2 in zip(te.ht1,te.ht2)])
    print(f"halftime test: {len(te)} matches never used for fitting ({te.date.min().date()}..{te.date.max().date()})")
    print(f"3-way log loss: model {ll(P_ht):.4f} | HT score only {ll(P_b):.4f} | pre-match ratings only {ll(P_pre):.4f} (v1 was 0.7941 / 0.8333 / 0.9520)")
    for k,nm in enumerate(["home","draw","away"]):
        p=P_ht[:,k]; yy=(y==k).astype(int); bins=np.digitize(p,[.1,.2,.3,.4,.5,.6,.7,.8,.9]); gap=max(abs(p[bins==b].mean()-yy[bins==b].mean()) for b in range(10) if (bins==b).sum()>100)
        print(f"  calibration {nm}: worst bucket gap {gap*100:.1f} pts (mean predicted {p.mean():.3f} vs actual {yy.mean():.3f})")
    json.dump(dict(a1=a1,a2=a2,c=c,H=H,F=[round(float(v),5) for v in S1.minute_cdf()],elo={f"{k[0]}|{k[1]}":round(v,1) for k,v in E.items()}),open("soccer_model.json","w"))
    print("saved; matches used for ratings since 2002:",len(allm))
if __name__=="__main__": run()
