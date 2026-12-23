"""Props v5: Platt / isotonic recalibration of the anytime-TD model (v3 B features), fit on the season BEFORE test. Test S=2024..2026 (model trained < S-1, calibrated on S-1, scored on S). Game-clustered bootstrap.
Guesses written BEFORE running:
 1. Platt (slope+intercept on logit) on S-1 improves OOT ll by >=0.001 vs raw.
 2. It fixes the top bin (>50%) to within 4 pts of hit.
 3. Isotonic is no better than Platt (too few top-bin rows).
 4. Slope fitted > 1 (model under-confident on heavy-TD guys).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
X = P0.load(); X = X[X.position.isin(["QB", "RB", "WR", "TE"])].sort_values(["player_id", "t"]).copy()
X["td"] = ((X.rushing_tds.fillna(0) + X.receiving_tds.fillna(0)) >= 1).astype(float)
g = X.groupby("player_id")
for c, n in (("td", "tdr"), ("carries", "car"), ("targets", "tgt"), ("rushing_tds", "rtd"), ("receiving_tds", "retd")):
    X[n] = g[c].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=1).mean())
X["tdr_f"] = g.td.transform(lambda s: s.shift(1).ewm(halflife=2.5, min_periods=1).mean())
X["n_prior"] = g.cumcount(); X["pos_n"] = X.position.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
X["touch"] = X.car.fillna(0) + X.tgt.fillna(0)
X = X[(X.n_prior >= 4) & (X.touch >= 2.0)].copy()
FB = ["tdr", "tdr_f", "car", "tgt", "rtd", "retd", "pos_n", "week", "imp_pts", "opp_imp", "spread", "is_home"]
lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
rows = []
for S in (2024, 2025, 2026):
    tr = X[X.season < S - 1]; ca = X[X.season == S - 1]; te = X[X.season == S]
    if len(te) == 0: continue
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_depth=3, min_samples_leaf=150, l2_regularization=2.0, random_state=0).fit(tr[FB], tr.td)
    pc = m.predict_proba(ca[FB])[:, 1]; pt = m.predict_proba(te[FB])[:, 1]
    pl = LogisticRegression(C=1e6).fit(lg(pc).reshape(-1, 1), ca.td); iso = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.95).fit(pc, ca.td)
    print(f"S={S}: platt slope {pl.coef_[0][0]:.3f} int {pl.intercept_[0]:+.3f} (cal n={len(ca)})")
    rows.append(pd.DataFrame(dict(g=te.game_id.values, S=S, o=te.td.values, raw=pt, platt=pl.predict_proba(lg(pt).reshape(-1, 1))[:, 1], iso=iso.predict(pt))))
R = pd.concat(rows); ll = lambda p: -(R.o * np.log(p.clip(.005, .995)) + (1 - R.o) * np.log(1 - p.clip(.005, .995)))
L = {k: ll(R[k]) for k in ("raw", "platt", "iso")}; ug, inv = np.unique(R.g.values, return_inverse=True)
def boot(d):
    s = np.bincount(inv, weights=d.values, minlength=len(ug)); n = np.bincount(inv, minlength=len(ug)); rng = np.random.default_rng(0); b = []
    for _ in range(400):
        ix = rng.integers(0, len(ug), len(ug)); b.append(s[ix].sum() / n[ix].sum())
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f"n={len(R)} games={len(ug)}")
for k in L: print(f"  ll {k:6s} {L[k].mean():.4f}")
for k in ("platt", "iso"):
    m, lo, hi = boot(L["raw"] - L[k]); print(f"  gain {k} vs raw: {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
m, lo, hi = boot(L["platt"] - L["iso"]); print(f"  platt minus iso ll: {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
for k in ("raw", "platt", "iso"):
    R["bin"] = pd.cut(R[k], [0, .1, .2, .3, .4, .5, 1]); print(k); print(R.groupby("bin", observed=True).agg(n=("o", "size"), said=(k, "mean"), hit=("o", "mean")).round(3).to_string())
for S in (2024, 2025, 2026):
    q = R[R.S == S]; 
    if len(q): print(S, "gain platt", round(float((L['raw'][R.S == S] - L['platt'][R.S == S]).mean()), 4))
