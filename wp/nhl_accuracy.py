"""How accurate is the NHL pregame model? Walk-forward (monthly refit) gd rating + home intercept, 2025-26 + 2026-27. usage: nhl_accuracy.py <dir with s2023..s2027.parquet>"""
import sys, numpy as np, pandas as pd
src = open("wp/nhl_wf_learn.py").read().split("def cmp")[0]; exec(src)
te = X[X.season >= 2026].copy(); te["ym"] = te.date.dt.to_period("M"); te["p"] = np.nan
for ym, g in te.groupby("ym"):
    tr = X[(X.date < g.date.min()) & (X.season >= 2024)]; m = LogisticRegression(C=100).fit(tr[["gd"]].values, tr.hw.values); te.loc[g.index, "p"] = m.predict_proba(g[["gd"]].values)[:, 1]
te = te.dropna(subset=["p"]); te["fav"] = np.where(te.p >= .5, te.p, 1 - te.p); te["hit"] = ((te.p >= .5) == (te.hw == 1)).astype(int)
rng = np.random.default_rng(0); b = [rng.choice(te.hit.values, len(te)).mean() for _ in range(2000)]
print(f"n={len(te)} favorite wins {te.hit.mean():.3f} CI {np.percentile(b,2.5):.3f}..{np.percentile(b,97.5):.3f}; always-home {te.hw.mean():.3f}; Brier {((te.p-te.hw)**2).mean():.4f} vs coin 0.2500 vs base-rate {((te.hw.mean()-te.hw)**2).mean():.4f}")
te["bk"] = pd.cut(te.fav, [.5, .55, .6, .65, .7, 1.0]); print(te.groupby("bk", observed=True).agg(n=("hit", "size"), said=("fav", "mean"), hit=("hit", "mean")).round(3).to_string())
print("by season hit:", te.groupby("season").hit.mean().round(3).to_dict())
