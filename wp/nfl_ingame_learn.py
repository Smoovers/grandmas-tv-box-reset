"""NFL in-game learn-the-game: lead vs time snapshots, nfl_wp (train<=2022) vs nflfastR wp vs plain spread/lead normal. Test = 2023+.
Guesses written BEFORE looking (see EXPERIMENT_LOG cycle 7)."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
sys.path.insert(0, "wp")
from features import make
df = pd.read_pickle(sys.argv[1])
df = df[df.posteam.notna() & df.game_seconds_remaining.notna() & df.score_differential.notna() & df.result.notna() & (df.result!=0) & (df.season_type=="REG")].copy()
df = df[df.play_type.isin(["pass","run","punt","field_goal","qb_kneel","qb_spike"]) | df.down.notna()]
y = (df.result>0).astype(int); X = make(df)
tr = df.season<=2022
m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
df["p"] = m.predict_proba(X)[:,1]; df["y"]=y; df["hsd"]=X["sd"].values
print("games", df.game_id.nunique(), "test games", df[~tr].game_id.nunique())
rng = np.random.default_rng(0)
def ll(g,col):
    c = g[col].clip(1e-4,1-1e-4); return -(g.y*np.log(c)+(1-g.y)*np.log(1-c))
def boot(g, a, b, n=1000):
    diff = (ll(g,a)-ll(g,b)).values
    return diff.mean(), np.percentile([rng.choice(diff, len(diff)).mean() for _ in range(n)], [2.5,97.5])
SIG = 11.6
for T in [1800, 900, 300, 120]:
    s = df[df.game_seconds_remaining<=T].sort_values(["game_id","game_seconds_remaining"], ascending=[True,False]).groupby("game_id").head(1)
    s = s[s.game_seconds_remaining>=T-60]; te = s[s.season>=2023].copy()
    fl = te.game_seconds_remaining/3600
    te["pn"] = norm.cdf((te.hsd + te.spread_line*fl)/(SIG*np.sqrt(fl+1e-3)))
    te["pw"] = te.home_wp
    te = te[te.pw.notna()]
    print(f"\n== snapshot ~{T//60} min left, n={len(te)} test games")
    d,ci = boot(te,"p","pw"); print(f" nfl_wp minus nflfastR logloss {d:+.4f} CI {ci[0]:+.4f}..{ci[1]:+.4f}  (neg = ours better)")
    d,ci = boot(te,"p","pn"); print(f" nfl_wp minus normal(spread,lead) {d:+.4f} CI {ci[0]:+.4f}..{ci[1]:+.4f}")
    print(f" ll ours {log_loss(te.y,te.p):.4f} fastR {log_loss(te.y,te.pw.clip(1e-4,1-1e-4)):.4f} normal {log_loss(te.y,te.pn.clip(1e-4,1-1e-4)):.4f}")
    te["lb"] = pd.cut(te.hsd, [-99,-15,-8,-4,-1,0,3,7,14,99], labels=["<=-15","-14..-8","-7..-4","-3..-1","0","1..3","4..7","8..14","15+"], right=True)
    print(" home lead bucket: n, actual home win, nfl_wp, fastR, normal")
    for k,g in te.groupby("lb", observed=True):
        print(f"  {k:8s} n={len(g):4d} act {g.y.mean():.3f} ours {g.p.mean():.3f} fastR {g.pw.mean():.3f} norm {g.pn.mean():.3f}")
    te["db"] = pd.cut(te.p,[0,.1,.3,.5,.7,.9,1])
    print(" ours calibration: ", "; ".join(f"{k} n={len(g)} pred {g.p.mean():.2f} act {g.y.mean():.2f}" for k,g in te.groupby("db", observed=True)))
te = df[~tr]
for lo,hi in [(.6,.7),(.7,.8),(.8,.9),(.9,.97)]:
    for name,col in [("ours","p"),("fastR","home_wp")]:
        q = te[(te[col]>=lo)&(te[col]<hi)]; q2 = te[(te[col]<=1-lo)&(te[col]>1-hi)]
        pred = np.r_[q[col].values, 1-q2[col].values]; act = np.r_[q.y.values, 1-q2.y.values]
        print(f"all plays fav-side {lo:.1f}-{hi:.2f} {name}: pred {pred.mean():.3f} act {act.mean():.3f} n={len(act)}")
