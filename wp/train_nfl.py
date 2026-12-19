import sys, joblib, numpy as np, pandas as pd, time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, brier_score_loss
from features import make
df = pd.read_pickle(sys.argv[1])
df = df[df.posteam.notna() & df.game_seconds_remaining.notna() & df.score_differential.notna() & (df.result!=0) & df.result.notna()].copy()
df = df[df.play_type.isin(["pass","run","punt","field_goal","qb_kneel","qb_spike"]) | df.down.notna()]
y = (df.result>0).astype(int); X = make(df)
print("plays", len(df), "games", df.game_id.nunique())
mono = [0]*len(X.columns)
def fit(Xt,yt):
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
    return m.fit(Xt,yt)
# out-of-time test: train <=2022, test 2023+
tr = df.season<=2022; te = ~tr
t=time.time(); m = fit(X[tr],y[tr]); print("fit s",round(time.time()-t))
p = m.predict_proba(X[te])[:,1]; yt = y[te]
bench = df.loc[te,"home_wp"].values; ok = ~np.isnan(bench)
print("OUT-OF-TIME 2023-26: plays",te.sum(),"games",df[te].game_id.nunique())
print(" ours   logloss %.4f brier %.4f"%(log_loss(yt,p), brier_score_loss(yt,p)))
print(" nflfastR logloss %.4f brier %.4f"%(log_loss(yt[ok],np.clip(bench[ok],1e-4,1-1e-4)), brier_score_loss(yt[ok],bench[ok])))
print(" naive 50%% logloss %.4f"%log_loss(yt,np.full(len(yt),.5)))
bins = np.linspace(0,1,11); idx = np.digitize(p,bins[1:-1])
print(" calibration (pred bucket -> predicted / actual / n):")
for b in range(10):
    s=idx==b
    if s.sum(): print("  %.1f-%.1f  %.3f  %.3f  %d"%(bins[b],bins[b+1],p[s].mean(),yt[s].mean(),s.sum()))
# late-game slice
sec = df.loc[te,"game_seconds_remaining"].values
for lo,hi in [(0,300),(300,900),(900,1800),(1800,3600)]:
    s=(sec>=lo)&(sec<hi); print(" sec %d-%d logloss %.4f (nflfastR %.4f)"%(lo,hi,log_loss(yt[s],p[s]),log_loss(yt[s&ok],np.clip(bench[s&ok],1e-4,1-1e-4))))
m2 = fit(X,y); joblib.dump(m2,"nfl_wp.joblib",compress=3)
print("final model trained on", df.game_id.nunique(), "games")
