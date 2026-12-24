"""Cycle 57 NHL: pregame model shape. Poisson ratings model vs tie-bumped vs logistic; totals calibration (over 5.5), under-dispersion.
Guesses written BEFORE running:
 G1 Independent-Poisson P(total>=6) overstates the real over-5.5 rate by 1-3 pts in the high-total bucket (goals are under-dispersed, var/mean .93).
 G2 A tie bump (fit on train regulation) improves regulation 3-way log loss by >=0.003 OOT, but changes home-win (incl OT/SO) log loss by <0.001 (CI spans 0).
 G3 Logistic on rating diff beats Poisson home-win by <0.002 ll (CI spans 0).
 G4 Rating model beats league base rate (home win ~.54) by >=0.008 ll OOT.
Data: data/nhl_goals.json.gz, train 2024-25 (season 2025), test 2025-26+. Game-clustered (per game) bootstrap = per-game mean bootstrap."""
import gzip, json, numpy as np, pandas as pd
from math import exp, lgamma, log
from sklearn.linear_model import LogisticRegression
d = json.load(gzip.open("data/nhl_goals.json.gz"))
rows = []
for gid, g in d.items():
    rg = [x for x in g["goals"] if x[0] <= 3]
    rh, ra = (rg[-1][3], rg[-1][4]) if rg else (0, 0)
    rows.append(dict(gid=gid, season=g["season"], h=g["home"], a=g["away"], hs=g["hs"], as_=g["as_"], rh=rh, ra=ra, last=g["last"]))
D = pd.DataFrame(rows).sort_values(["season", "gid"]).reset_index(drop=True)
print(D.groupby("season").size().to_dict(), "last:", D["last"].value_counts().to_dict())
# running ratings within season: shrunk GF/GA per game (regulation goals + OT excluded: use regulation score)
K = 12; LH, LA = 3.15, 2.95
GF = {}; GA = {}; N = {}
lam = []
for s, gs in D.groupby("season", sort=False):
    st = {}
    gp_prev = []
    for r in gs.itertuples():
        def get(t): return st.get(t, [0.0, 0.0, 0])
        h, a = get(r.h), get(r.a)
        L = (LH + LA) / 2
        def att(x): return (x[0] + K * L) / (x[2] + K) - L
        def dfn(x): return (x[1] + K * L) / (x[2] + K) - L
        lh = max(0.5, LH + att(h) + dfn(a)); la = max(0.5, LA + att(a) + dfn(h))
        lam.append((r.Index, lh, la, min(h[2], a[2])))
        st[r.h] = [h[0] + r.rh, h[1] + r.ra, h[2] + 1]; st[r.a] = [a[0] + r.ra, a[1] + r.rh, a[2] + 1]
lam = pd.DataFrame(lam, columns=["i", "lh", "la", "gp"]).set_index("i"); D = D.join(lam); D = D[D.gp >= 8].copy()
def pm(l, n=15): return np.array([exp(-l + k * log(l) - lgamma(k + 1)) for k in range(n)])
def probs(lh, la):
    P = np.outer(pm(lh), pm(la)); return P
tr = D[D.season == 2025]; te = D[D.season >= 2026]
print("train n", len(tr), "test n", len(te))
# fit tie bump b on train regulation
def reg3(lh, la, b):
    P = probs(lh, la); t = np.trace(P); w = np.tril(P, -1).sum(); l = np.triu(P, 1).sum()   # rows = home goals: tril = home>away
    t2 = t * (1 + b); sc = (1 - t2) / (w + l); return w * sc, t2, l * sc
def reg_ll(df, b):
    s = 0
    for r in df.itertuples():
        w, t, l = reg3(r.lh, r.la, b); p = w if r.rh > r.ra else (l if r.rh < r.ra else t); s += -log(max(p, 1e-9))
    return s / len(df)
bs = [0, .1, .2, .3, .4, .5]; trl = [reg_ll(tr, b) for b in bs]; bb = bs[int(np.argmin(trl))]; print("tie bump b grid ll", dict(zip(bs, np.round(trl, 4))), "best", bb)
# OT/SO home share given tie after reg
tied = tr[tr.rh == tr.ra]; q = (tied.hs > tied.as_).mean(); print(f"home share when tied after 60 (train): {q:.3f} n={len(tied)}")
def hw(df, b):
    out = []
    for r in df.itertuples():
        w, t, l = reg3(r.lh, r.la, b); out.append(w + t * q)
    return np.array(out)
yt = (te.hs > te.as_).values.astype(float); yr = (tr.hs > tr.as_).values.astype(float)
ll = lambda p, y: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
p0, p1 = hw(te, 0), hw(te, bb); base = np.full(len(te), yr.mean())
# logistic on rating diff
def feat(df): return np.c_[(df.lh - df.la).values]
lg = LogisticRegression(C=100).fit(feat(tr), yr); p2 = lg.predict_proba(feat(te))[:, 1]
def boot(x):
    rng = np.random.default_rng(0); n = len(x); b = [x[rng.integers(0, n, n)].mean() for _ in range(2000)]; return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f"home win ll: base {ll(base,yt).mean():.4f} poisson {ll(p0,yt).mean():.4f} tiebump {ll(p1,yt).mean():.4f} logistic {ll(p2,yt).mean():.4f}")
for nm, a, b in (("rating(poisson) vs base", ll(base, yt), ll(p0, yt)), ("tiebump vs poisson", ll(p0, yt), ll(p1, yt)), ("logistic vs poisson", ll(p0, yt), ll(p2, yt))):
    m, lo, hi = boot(a - b); print(f"  gain {nm}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
# regulation 3-way test
def regtest(df, b):
    o = []
    for r in df.itertuples():
        w, t, l = reg3(r.lh, r.la, b); p = w if r.rh > r.ra else (l if r.rh < r.ra else t); o.append(-log(max(p, 1e-9)))
    return np.array(o)
m, lo, hi = boot(regtest(te, 0) - regtest(te, bb)); print(f"regulation 3-way gain tiebump vs poisson: {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
tt = te.copy(); tt["tie_p0"] = [reg3(r.lh, r.la, 0)[1] for r in te.itertuples()]; tt["tie_p1"] = [reg3(r.lh, r.la, bb)[1] for r in te.itertuples()]
print(f"tie after 60: actual {(te.rh==te.ra).mean():.3f} poisson {tt.tie_p0.mean():.3f} bumped {tt.tie_p1.mean():.3f}")
# totals: P(total reg goals >=6) by Poisson vs actual (use final goals incl OT, no SO: use reg+OT goals = len goals ... approx use rh+ra)
tot = (te.rh + te.ra).values; pov = np.array([1 - pm(r.lh + r.la, 25)[:6].sum() for r in te.itertuples()])
te2 = te.assign(pov=pov, ov=(tot >= 6).astype(float)); te2["bin"] = pd.qcut(te2.pov, 4)
print("over 5.5 (reg goals>=6) by Poisson-pred quartile:"); print(te2.groupby("bin", observed=True).agg(n=("ov", "size"), said=("pov", "mean"), hit=("ov", "mean")).round(3).to_string())
m, lo, hi = boot((te2.ov - te2.pov).values); print(f"overall hit-said {m:+.3f} [{lo:+.3f},{hi:+.3f}]  var/mean of reg total {tot.var()/tot.mean():.3f}")
