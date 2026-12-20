"""Independent soccer model: results only, NO odds as input. Elo + attack/defence form + home/away split + rest + h2h.
Out-of-time test (train <= 2022, test 2023+). Books are only a yardstick for the test, never a feature."""
import pandas as pd, numpy as np, math, json, sys
from collections import defaultdict, deque
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
d = pd.read_csv("data/fd_matches.csv.gz", low_memory=False); d["Date"] = pd.to_datetime(d.Date, errors="coerce")
d = d[d.FTR.isin(["H", "D", "A"]) & d.Date.notna() & d.FTHG.notna()].sort_values("Date").reset_index(drop=True)
trip = [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"), ("B365H", "B365D", "B365A")]
bh = np.full(len(d), np.nan); bd = bh.copy(); ba = bh.copy()
for a, b, c in trip:
    if a in d:
        m = np.isnan(bh) & pd.to_numeric(d[a], errors="coerce").notna().values & pd.to_numeric(d[b], errors="coerce").notna().values & pd.to_numeric(d[c], errors="coerce").notna().values
        bh[m] = pd.to_numeric(d[a], errors="coerce").values[m]; bd[m] = pd.to_numeric(d[b], errors="coerce").values[m]; ba[m] = pd.to_numeric(d[c], errors="coerce").values[m]
s = 1 / bh + 1 / bd + 1 / ba; d["bH"], d["bD"], d["bA"] = (1 / bh) / s, (1 / bd) / s, (1 / ba) / s
elo = defaultdict(lambda: 1500.0); last = {}; gf = defaultdict(lambda: deque(maxlen=10)); ga = defaultdict(lambda: deque(maxlen=10))
hgf = defaultdict(lambda: deque(maxlen=8)); agf = defaultdict(lambda: deque(maxlen=8)); pts = defaultdict(lambda: deque(maxlen=6)); h2h = defaultdict(lambda: deque(maxlen=4))
lg_goals = defaultdict(lambda: [1.5, 1.2, 1])   # running league mean home/away goals
rows = []
for r in d.itertuples():
    k1 = (r.Div, r.HomeTeam); k2 = (r.Div, r.AwayTeam); L = lg_goals[r.Div]; mh, ma = L[0] / max(L[2], 1), L[1] / max(L[2], 1)
    def m_(q, dflt): return (sum(q) + 3 * dflt) / (len(q) + 3)           # shrink to league mean with 3 pseudo-games
    att1 = m_(gf[k1], mh) / mh; def1 = m_(ga[k1], ma) / ma; att2 = m_(gf[k2], ma) / ma; def2 = m_(ga[k2], mh) / mh
    rest1 = min((r.Date - last[k1]).days, 14) if k1 in last else 7; rest2 = min((r.Date - last[k2]).days, 14) if k2 in last else 7
    key = (r.Div,) + tuple(sorted([r.HomeTeam, r.AwayTeam]))
    hm = [(1 if (x[0] == r.HomeTeam) == (x[1] > 0) else -1) if x[1] != 0 else 0 for x in h2h[key]]
    rows.append((elo[k1] - elo[k2], math.log(att1 * def2 / max(att2 * def1, 1e-3)), m_(hgf[k1], mh) - m_(agf[k2], ma), np.mean(list(pts[k1])) - np.mean(list(pts[k2])) if pts[k1] and pts[k2] else 0.0, rest1 - rest2, np.mean(hm) if hm else 0.0))
    hg, ag = r.FTHG, r.FTAG; gd = hg - ag; e1 = 1 / (1 + 10 ** (-(elo[k1] - elo[k2] + 60) / 400)); act = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
    kf = 20 * (1 + math.log(1 + abs(gd)) * 0.6); elo[k1] += kf * (act - e1); elo[k2] -= kf * (act - e1)
    gf[k1].append(hg); ga[k1].append(ag); gf[k2].append(ag); ga[k2].append(hg); hgf[k1].append(hg); agf[k2].append(ag)
    pts[k1].append(3 if gd > 0 else 1 if gd == 0 else 0); pts[k2].append(3 if gd < 0 else 1 if gd == 0 else 0); h2h[key].append((r.HomeTeam, gd)); last[k1] = last[k2] = r.Date
    L[0] += hg; L[1] += ag; L[2] += 1
F = pd.DataFrame(rows, columns=["elo", "attdef", "homeaway", "pts", "rest", "h2h"]); d = pd.concat([d, F], axis=1)
y = d.FTR.map({"H": 0, "D": 1, "A": 2}).values; ok = (d.groupby("Div").cumcount() > 80).values       # skip each league's burn-in
tr = ok & (d.Date < "2023-01-01").values; te = ok & (d.Date >= "2023-01-01").values
bk = te & d.bH.notna().values
def fit(cols):
    m = LogisticRegression(C=1.0, max_iter=800).fit(d.loc[tr, cols], y[tr]); return m
print("train", tr.sum(), "test", te.sum(), "test with book price", bk.sum())
base = np.bincount(y[tr]) / tr.sum(); print("always league base rates     logloss %.4f" % log_loss(y[te], np.tile(base, (te.sum(), 1))))
res = {}
for name, cols in [("Elo only", ["elo"]), ("+ attack/defence form", ["elo", "attdef"]), ("+ home/away goals", ["elo", "attdef", "homeaway"]), ("+ points form", ["elo", "attdef", "homeaway", "pts"]), ("+ rest, head to head (all)", ["elo", "attdef", "homeaway", "pts", "rest", "h2h"])]:
    m = fit(cols); P = m.predict_proba(d.loc[te, cols]); Pk = m.predict_proba(d.loc[bk, cols])
    book = np.column_stack([d.bH, d.bD, d.bA])[bk]; res[name] = (log_loss(y[te], P), log_loss(y[bk], Pk), log_loss(y[bk], book))
    print(f"{name:28s} logloss all-test {res[name][0]:.4f} | on games with a book price: model {res[name][1]:.4f} vs book {res[name][2]:.4f}")
# the live-model is what ships: refit on everything and dump coefficients + ratings
cols = ["elo", "attdef", "homeaway", "pts", "rest", "h2h"]; m = LogisticRegression(C=1.0, max_iter=800).fit(d.loc[ok, cols], y[ok])
from scipy.optimize import minimize
from scipy.stats import poisson
trm = d[ok & (d.Date < "2026-12-31").values]; dd = (trm.elo.values + 60) / 400
def nll(x): return -(poisson.logpmf(trm.FTHG.values, np.exp(x[0] + x[2] * dd)) + poisson.logpmf(trm.FTAG.values, np.exp(x[1] - x[2] * dd))).sum()
a1, a2, cc = minimize(nll, [0.3, 0.0, 0.5], method="Nelder-Mead").x; print("goal-rate fit on new Elo: a1 %.3f a2 %.3f c %.3f" % (a1, a2, cc))
json.dump({"a1": a1, "a2": a2, "c": cc, "H": 60.0, "cols": cols, "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(), "elo": {f"{k[0]}|{k[1]}": v for k, v in elo.items()}, "league_goals": {k: v for k, v in lg_goals.items()}}, open("wp/indep_soccer_model.json", "w"))
print("latest match in data:", d.Date.max().date(), "teams rated:", len(elo))
# calibration of the full model on test: predicted home prob buckets
cols = ["elo", "attdef", "homeaway", "pts", "rest", "h2h"]; m2 = fit(cols); P = m2.predict_proba(d.loc[te, cols])
b = pd.cut(P[:, 0], [0, .2, .3, .4, .5, .6, .7, .8, 1]); print(pd.DataFrame({"b": b, "p": P[:, 0], "y": (y[te] == 0)}).groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean")).round(3).to_string())
