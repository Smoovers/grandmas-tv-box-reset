"""Does making the pregame line an explicit, time-weighted prior beat the current model? Out-of-time (train <=2022, test 2023+)."""
import numpy as np, pandas as pd, json, time
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
SIG=json.load(open("spread_sigma.json"))
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
def variants(X,y,tr,te,sig,total,label):
    X=X.copy(); X["prior_logit"]=lg(norm.cdf(X.spread/sig)); X["prior_t"]=X.prior_logit*np.sqrt(X.sec/total)
    base=[c for c in X.columns if c not in("prior_logit","prior_t")]; out={}
    def hgb(f,leaf=200,nodes=48,it=350):
        m=HistGradientBoostingClassifier(max_iter=it,learning_rate=0.06,max_leaf_nodes=nodes,min_samples_leaf=leaf,l2_regularization=1.0,random_state=0).fit(X.loc[tr,f],y[tr]); return m.predict_proba(X.loc[te,f])[:,1]
    p0=hgb(base); out["A current model"]=p0
    out["B + explicit prior (logit, time-weighted)"]=hgb(base+["prior_logit","prior_t"])
    out["C B + heavier regularization"]=hgb(base+["prior_logit","prior_t"],leaf=3000,nodes=24,it=250)
    # D: logistic on engineered terms (cannot memorise individual games)
    lf=["sd_sqrt","prior_t","prior_logit"]
    Z=lambda d:np.column_stack([d.sd_sqrt,d.prior_t,d.prior_logit*(d.sec/total)**1.0,d.sd/ (1+np.sqrt(d.sec)),d.ot,d.sd*(d.sec<300),d.sd_sqrt*(d.sec<300)])
    lr=LogisticRegression(C=2.0,max_iter=500).fit(Z(X[tr]),y[tr]); out["D logistic (robust)"]=lr.predict_proba(Z(X[te]))[:,1]
    # E: average of C and D
    out["E blend of C and D"]=0.5*out["C B + heavier regularization"]+0.5*out["D logistic (robust)"]
    yt=y[te]; sec=X.loc[te,"sec"].values
    print(f"-- {label} (test plays {te.sum():,})")
    for k,p in out.items():
        parts=[log_loss(yt[(sec>=a)&(sec<b)],p[(sec>=a)&(sec<b)]) for a,b in [(0,total*.25),(total*.25,total*.5),(total*.5,total*.75),(total*.75,total+1)]]
        print(f"  {k:46s} logloss {log_loss(yt,p):.4f}  by time left (late→early) "+" ".join(f"{v:.4f}" for v in parts),flush=True)
# ---- NFL
from features import make
df=pd.read_pickle("/home/claude/data/nfl_all.pkl"); df=df[df.posteam.notna()&df.game_seconds_remaining.notna()&df.score_differential.notna()&(df.result!=0)&df.result.notna()].copy()
X=make(df).fillna(0); X.index=df.index; y=(df.result>0).astype(int).values; tr=(df.season<=2022).values; variants(X,y,tr,~tr,SIG["nfl"],3600,"NFL")
# ---- NBA
import multi
N,_=multi.nba(); feats=[c for c in N.columns if c not in("season","gid","y","w")]; N=N[N.has_sp==1].fillna(0).reset_index(drop=True)
y=N.y.values; tr=(N.season<=2022).values; variants(N[feats],y,tr,~tr,SIG["nba"],2880,"NBA (games with a pregame spread)")
