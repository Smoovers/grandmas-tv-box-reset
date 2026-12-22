"""Does a Platt (logit slope) recalibration of nfl_wp help out of time? model <=2019, calib fit on 2020-22, test 2023+ (raw vs calibrated vs nflfastR)."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "wp")
from features import make
df = pd.read_pickle(sys.argv[1])
df = df[df.posteam.notna() & df.game_seconds_remaining.notna() & df.score_differential.notna() & df.result.notna() & (df.result!=0) & (df.season_type=="REG")].copy()
df = df[df.play_type.isin(["pass","run","punt","field_goal","qb_kneel","qb_spike"]) | df.down.notna()]
y = (df.result>0).astype(int).values; X = make(df)
mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
a = (df.season<=2019).values; c = df.season.between(2020,2022).values; t = (df.season>=2023).values
m = mk().fit(X[a], y[a]); p = m.predict_proba(X)[:,1]
lg = lambda q: np.log(np.clip(q,1e-4,1-1e-4)/(1-np.clip(q,1e-4,1-1e-4)))
cal = LogisticRegression(C=1e6).fit(lg(p[c]).reshape(-1,1), y[c])
print("platt on 2020-22: slope %.3f intercept %.3f"%(cal.coef_[0][0], cal.intercept_[0]))
pc = cal.predict_proba(lg(p).reshape(-1,1))[:,1]
# also: model trained <=2022 raw (the one in cycle comparison)
m2 = mk().fit(X[df.season.values<=2022], y[df.season.values<=2022]); p2 = m2.predict_proba(X)[:,1]
h = df.home_wp.values; ok = t & ~np.isnan(h)
yy = y; gid = df.game_id.values
def ll(q): q=np.clip(q,1e-4,1-1e-4); return -(yy*np.log(q)+(1-yy)*np.log(1-q))
games = pd.Series(gid[ok]).astype("category").cat.codes.values; ng = games.max()+1
def gm(v):  # per-game mean loss diff sums for clustered bootstrap
    s = np.bincount(games, weights=v, minlength=ng); n = np.bincount(games, minlength=ng); return s, n
rng = np.random.default_rng(0)
def cmp(n1, q1, n2, q2):
    d = (ll(q1)-ll(q2))[ok]; s,n = gm(d); bs=[]
    for _ in range(500):
        i = rng.integers(0,ng,ng); bs.append(s[i].sum()/n[i].sum())
    print(f" {n1} minus {n2}: {d.mean():+.5f} CI {np.percentile(bs,2.5):+.5f}..{np.percentile(bs,97.5):+.5f}")
print("test plays", ok.sum(), "games", ng)
for nm,q in [("raw<=2019",p),("platt<=2019",pc),("raw<=2022",p2),("nflfastR",h)]: print(f" {nm} logloss {ll(q)[ok].mean():.5f}")
cmp("platt","platt".join([""," "]) and pc,"raw<=2019",p)
cmp("platt",pc,"nflfastR",h)
cmp("raw<=2022",p2,"nflfastR",h)
cmp("raw<=2019",p,"nflfastR",h)
for lo,hi in [(.6,.7),(.7,.8),(.8,.9),(.9,.97)]:
    for nm,q in [("raw19",p),("platt",pc),("raw22",p2),("fastR",h)]:
        qq = np.where(q>=.5,q,1-q); act = np.where(q>=.5,yy,1-yy); s = ok&(qq>=lo)&(qq<hi)
        print(f" fav {lo:.1f}-{hi:.2f} {nm}: pred {qq[s].mean():.3f} act {act[s].mean():.3f} n={s.sum()}")
# split by game time
sec = df.game_seconds_remaining.values
for lo,hi in [(0,300),(300,900),(900,1800),(1800,3601)]:
    s = ok&(sec>=lo)&(sec<hi)
    print(f" sec {lo}-{hi}: raw19 {ll(p)[s].mean():.4f} platt {ll(pc)[s].mean():.4f} raw22 {ll(p2)[s].mean():.4f} fastR {ll(h)[s].mean():.4f}")
