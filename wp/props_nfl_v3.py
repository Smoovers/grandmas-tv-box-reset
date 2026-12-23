"""Props v3: anytime-TD prop (rush+rec TD >= 1) for RB/WR/TE/QB, plus passing top-bin shrink. Out of time: test S in 2023..2026, trained on seasons < S. Game-clustered bootstrap.
Guesses written BEFORE running:
 1. Anytime-TD rate: RB with avg >=12 carries ~45%; WR/TE with avg >=7 targets ~33%; QB with >=4 carries ~12%. 
 2. A classifier on usage + rolling TD rate + team implied points beats a plain shrunk rolling TD rate by >=0.005 log loss.
 3. Team implied points alone adds >=0.003 ll (beyond usage).
 4. Calibration: top decile hits within 3 pts of said.
 5. Passing yards: shrinking over-confident probs (p>.7 / <.3) toward .5 with a factor fit on previous seasons improves OOT ll by >=0.002.
Usage: python3 wp/props_nfl_v3.py (data from wp/props_fetch.sh)"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingClassifier
X = P0.load(); X = X[X.position.isin(["QB", "RB", "WR", "TE"])].sort_values(["player_id", "t"]).copy()
X["td"] = ((X.rushing_tds.fillna(0) + X.receiving_tds.fillna(0)) >= 1).astype(float)
g = X.groupby("player_id")
for c, n in (("td", "tdr"), ("carries", "car"), ("targets", "tgt"), ("rushing_tds", "rtd"), ("receiving_tds", "retd")):
    X[n] = g[c].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=1).mean())
X["tdr_f"] = g.td.transform(lambda s: s.shift(1).ewm(halflife=2.5, min_periods=1).mean())
X["n_prior"] = g.cumcount(); X["pos_n"] = X.position.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
X["touch"] = X.car.fillna(0) + X.tgt.fillna(0)
X = X[(X.n_prior >= 4) & (X.touch >= 2.0)].copy()
FA = ["tdr", "tdr_f", "car", "tgt", "rtd", "retd", "pos_n", "week"]; FB = FA + ["imp_pts", "opp_imp", "spread", "is_home"]
print("rates (all seasons, avg usage cut):")
for nm, m in (("RB car>=12", (X.position == "RB") & (X.car >= 12)), ("WR/TE tgt>=7", X.position.isin(["WR", "TE"]) & (X.tgt >= 7)), ("QB car>=4", (X.position == "QB") & (X.car >= 4))):
    print(f"  {nm}: {X[m].td.mean():.3f} (n={m.sum()})")
rows = []
for S in (2023, 2024, 2025, 2026):
    tr = X[X.season < S]; te = X[X.season == S]
    if len(te) == 0: continue
    mk = lambda f: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_depth=3, min_samples_leaf=150, l2_regularization=2.0, random_state=0).fit(tr[f], tr.td)
    mA, mB = mk(FA), mk(FB)
    # baseline: rolling TD rate shrunk toward position mean (fit on train)
    pm = tr.groupby("position").td.mean(); base = (0.7 * te.tdr + 0.3 * te.position.map(pm)).clip(0.01, 0.9)
    rows.append(pd.DataFrame(dict(g=te.game_id.values, S=S, o=te.td.values, base=base.values, A=mA.predict_proba(te[FA])[:, 1], B=mB.predict_proba(te[FB])[:, 1], pos=te.position.values)))
R = pd.concat(R_ for R_ in rows); ll = lambda p: -(R.o * np.log(p.clip(.005, .995)) + (1 - R.o) * np.log(1 - p.clip(.005, .995)))
L = {k: ll(R[k]) for k in ("base", "A", "B")}; ug, inv = np.unique(R.g.values, return_inverse=True)
def boot(d):
    s = np.bincount(inv, weights=d.values, minlength=len(ug)); n = np.bincount(inv, minlength=len(ug)); rng = np.random.default_rng(0); b = []
    for _ in range(300):
        ix = rng.integers(0, len(ug), len(ug)); b.append(s[ix].sum() / n[ix].sum())
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f"\nanytime TD: n={len(R)} player-games, games={len(ug)}, base rate {R.o.mean():.3f}")
for k in L: print(f"  ll {k:5s} {L[k].mean():.4f}")
for a, b in (("base", "A"), ("base", "B"), ("A", "B")):
    m, lo, hi = boot(L[a] - L[b]); print(f"  gain {b} vs {a}: {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
R["bin"] = pd.cut(R.B, [0, .1, .2, .3, .4, .5, .7, 1]); print(R.groupby("bin", observed=True).agg(n=("o", "size"), said=("B", "mean"), hit=("o", "mean")).round(3).to_string())
for p in ("QB", "RB", "WR", "TE"):
    q = R[R.pos == p]; print(f"  {p}: n={len(q)} said {q.B.mean():.3f} hit {q.o.mean():.3f} ll B {ll(R.B)[R.pos==p].mean():.4f} base {L['base'][R.pos==p].mean():.4f}")
# --- passing top-bin shrink: use v1 pipeline output? re-run passing with shrink factor fit on previous test seasons
import props_nfl_v1 as V1
P0.STATS = {"passing_yards": P0.STATS["passing_yards"]}
import io, contextlib
Xp = P0.load(); I = V1.injuries(); stat = "passing_yards"; pos, use, thr = P0.STATS[stat]
Pm = P0.build(Xp, stat); Pm = V1.add_inj(Pm, Xp, stat, I); Pm = Pm[Pm.n_prior >= 4]; elig = Pm[Pm.m >= thr]; rr = []
for S in (2023, 2024, 2025, 2026):
    tr = Pm[(Pm.season < S - 2) & (Pm.n_prior >= 3)]; cal = elig[(elig.season >= S - 2) & (elig.season <= S - 1)]; te = elig[elig.season == S]
    if len(te) == 0: continue
    m0 = V1.fit(tr, V1.F0, stat); cal = cal.assign(mu=m0.predict(cal[V1.F0])); te = te.assign(mu=m0.predict(te[V1.F0])); tab = P0.dist_table(cal.mu.values, cal[stat].values)
    for df, tag in ((cal, "cal"), (te, "te")):
        for r in df.itertuples():
            for f in (0.8, 0.9, 1.0, 1.1, 1.25):
                line = np.floor(r.m * f) + .5; rr.append(dict(g=r.game_id, S=S, tag=tag, o=float(getattr(r, stat) > line), p=P0.p_over(r.mu, line, tab)))
Q = pd.DataFrame(rr); lg = lambda p: np.log(p / (1 - p)); sg = lambda z: 1 / (1 + np.exp(-z))
out = []
for S in (2023, 2024, 2025, 2026):
    c = Q[(Q.S == S) & (Q.tag == "cal")]; t = Q[(Q.S == S) & (Q.tag == "te")]
    if len(t) == 0: continue
    ks = np.linspace(0.6, 1.0, 21); best = ks[np.argmin([-(c.o * np.log(sg(k * lg(c.p))) + (1 - c.o) * np.log(1 - sg(k * lg(c.p)))).mean() for k in ks])]
    t = t.assign(ps=sg(best * lg(t.p)), k=best); out.append(t)
T = pd.concat(out); l0 = -(T.o * np.log(T.p) + (1 - T.o) * np.log(1 - T.p)); l1 = -(T.o * np.log(T.ps) + (1 - T.o) * np.log(1 - T.ps))
ug, inv = np.unique(T.g.values, return_inverse=True); m, lo, hi = boot(l0 - l1)
print(f"\npassing shrink (k fit on the calibration seasons, per S): k by S = {T.groupby('S').k.first().round(2).to_dict()}; ll {l0.mean():.4f} -> {l1.mean():.4f}; gain {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
T["bin"] = pd.cut(T.p, [0, .2, .35, .65, .8, 1]); print(T.groupby("bin", observed=True).agg(n=("o", "size"), said=("p", "mean"), hit=("o", "mean")).round(3).to_string())
