"""NHL cycle 18 learn-the-game: which rating, and walk-forward shadow of the cycle-14 candidates.
Usage: nhl_wf_learn.py <dir with s2023..s2027.parquet>   Reg season only. Walk-forward: score each month of 2025-26 and 2026-27 with a logistic fit on ALL earlier games (2023-24 warm-up skipped for fit).
GUESSES written BEFORE running (2026-12-22 cycle 18):
 1. Goal-diff rating beats points-%/win-% rating out-of-time by >=0.002 log loss (one-goal and OT games are luck).
 2. Full-season shrunk rating beats a last-20-games rolling rating (no hot hand); last-20 worse by >=0.002.
 3. Re-fitting the home intercept on a trailing window (last ~1 season) beats a fixed all-history intercept by ~0.001-0.003 (home ice fell to ~52%).
 4. B2B-diff term in the walk-forward model gains >=0.002 log loss over rating+home only but its CI crosses 0.
 5. Home-team win share in 1-goal games decided in regulation vs OT can't be told here; instead: teams' prior-season goal-diff prior is worth keeping (prior=0.7 beats 0 and 1.0 by >0.001 log loss).
"""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
D = sys.argv[1]
S = pd.concat([pd.read_parquet(f"{D}/s{y}.parquet", columns=["game_id","game_type","game_date","home_team_abbr","away_team_abbr","home_score","away_score","season"]) for y in (2023,2024,2025,2026,2027)])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
S["date"] = pd.to_datetime(S.game_date); S = S.sort_values(["date","game_id"]).reset_index(drop=True)
S["margin"] = S.home_score - S.away_score; S["hw"] = (S.margin > 0).astype(int)
def build(K=10, PRI=0.7, win20=False):
    tot={}; gp={}; pts={}; hist={}; lastd={}; recent={}; prev={}; seas=None; rows=[]
    for r in S.itertuples():
        if r.season != seas:
            prev = {t: tot[t]/gp[t] for t in tot if gp[t] >= 20}; tot={}; gp={}; pts={}; recent={}; seas=r.season
        def gd(t): return (tot.get(t,0)+K*PRI*prev.get(t,0))/(gp.get(t,0)+K)
        def pp(t): return (pts.get(t,0)+K*0.5)/(gp.get(t,0)+K) - 0.5   # win share, shrunk
        def l20(t):
            x = recent.get(t, [])[-20:]; return (sum(x)+8*PRI*prev.get(t,0))/(len(x)+8)
        h, a = r.home_team_abbr, r.away_team_abbr
        def b2b(t): return int(bool(hist.get(t)) and (r.date-hist[t][-1]).days == 1)
        rows.append(dict(season=r.season, date=r.date, hw=r.hw, gh=min(gp.get(h,0),gp.get(a,0)),
            gd=gd(h)-gd(a), win=pp(h)-pp(a), l20=l20(h)-l20(a), b2b=b2b(h)-b2b(a)))
        for t,m,w in ((h,r.margin,r.margin>0),(a,-r.margin,r.margin<0)):
            tot[t]=tot.get(t,0)+m; gp[t]=gp.get(t,0)+1; pts[t]=pts.get(t,0)+int(w); recent.setdefault(t,[]).append(m); hist.setdefault(t,[]).append(r.date)
    return pd.DataFrame(rows)
X = build(); X = X[X.gh >= 8].reset_index(drop=True)
def ll(p, y): p = np.clip(p, 1e-4, 1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
def wf(cols, window=None, start_season=2025):
    """walk-forward by month: fit on earlier games (optionally trailing window of N games), predict month. returns per-game ll aligned to test rows"""
    te = X[X.season >= 2026].copy(); te["ym"] = te.date.dt.to_period("M"); out = pd.Series(np.nan, index=te.index)
    for ym, g in te.groupby("ym"):
        tr = X[(X.date < g.date.min()) & (X.season >= 2024)]
        if window: tr = tr.tail(window)
        m = LogisticRegression(C=100).fit(tr[cols].values, tr.hw.values)
        out[g.index] = ll(m.predict_proba(g[cols].values)[:,1], g.hw.values)
    return out.dropna()
def cmp(a, b, name, B=2000):
    d = (b - a).values; rng = np.random.default_rng(1); bs = [rng.choice(d, len(d)).mean() for _ in range(B)]
    print(f"  {name}: ll A {a.mean():.4f} B {b.mean():.4f}  gain(A over B) {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}  n={len(d)}")
print("games", len(X), "test", (X.season>=2026).sum(), "home win test", X[X.season>=2026].hw.mean().round(3))
print("\n[1] rating type (rating only + home intercept, walk-forward)")
g, w, l = wf(["gd"]), wf(["win"]), wf(["l20"])
cmp(g, w, "goal-diff vs win-share"); cmp(g, l, "full-season GD vs last-20 GD")
print("\n[3] home intercept window")
full = wf(["gd"]); tr1 = wf(["gd"], window=1300)
cmp(tr1, full, "trailing-1300-games fit vs all-history fit")
print("\n[4] B2B diff term"); cmp(wf(["gd","b2b"]), full, "gd+b2b vs gd")
print("\n[5] prior weight")
for pri in (0.0, 0.7, 1.0):
    X0 = build(PRI=pri); X0 = X0[X0.gh >= 8].reset_index(drop=True); Xs = X; X = X0
    r = wf(["gd"]); print(f"  PRI={pri}: test ll {r.mean():.4f} n={len(r)}"); X = Xs
print("\nby season test ll (gd walk-forward):", full.groupby(X.loc[full.index,'season']).mean().round(4).to_dict())
