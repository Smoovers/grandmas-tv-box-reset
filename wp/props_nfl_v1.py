"""Props v1: (A) teammate-out usage shift from the weekly injury report, (B) walk-forward distribution rebuilt on the previous 2 seasons.
2x2 test vs v0 and plain-average baseline, out of time, per test season S in 2023..2026: mean model fit on seasons < S-2, distribution built on S-2..S-1, test on S.
Log loss on over/under at lines 0.8..1.25x the rolling mean; bootstrap clustered by game. Usage: python3 wp/props_nfl_v1.py"""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingRegressor
D = "/tmp/props/"
def injuries():
    I = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(D + "injuries_*.csv"))])
    I = I[(I.game_type == "REG") & I.report_status.isin(["Out", "Doubtful"])]
    return I[["season", "week", "team", "gsis_id", "report_status"]].drop_duplicates(["season", "week", "gsis_id"])
def add_inj(P, X, stat, I):
    use = P0.STATS[stat][1]
    # prior usage of every player (all positions in group) -> team usage lost = sum of ewm usage of teammates listed Out/Doubtful that week
    U = X[X.position.isin(P0.STATS[stat][0])].sort_values(["player_id", "t"]).copy()
    U["u_prior"] = U.groupby("player_id")[use].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())
    last = U.groupby("player_id").tail(1)  # latest known usage for players who did not play in a given week: use last prior before that week
    # lookup: usage of out player = their ewm of games before that week -> merge_asof by player/time
    O = I.merge(U[["player_id"]].drop_duplicates(), left_on="gsis_id", right_on="player_id")
    O["t"] = O.season * 100 + O.week
    Uall = U[["player_id", "t", use]].copy(); Uall["ew"] = U.groupby("player_id")[use].transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    Uall = Uall.sort_values("t"); O = O.sort_values("t")
    O = pd.merge_asof(O, Uall[["player_id", "t", "ew"]].rename(columns={"t": "t_last"}), left_on="t", right_on="t_last", by="player_id", direction="backward", allow_exact_matches=False)
    O = O.dropna(subset=["ew"]); lost = O.groupby(["season", "week", "team"], as_index=False).ew.sum().rename(columns={"ew": "lost_use"})
    P = P.merge(lost, on=["season", "week", "team"], how="left"); P["lost_use"] = P.lost_use.fillna(0.0)
    P["lost_share"] = P.lost_use / (P.u.clip(lower=0.5) + P.lost_use)
    # own questionable flag
    Q = pd.concat([pd.read_csv(f, low_memory=False, usecols=["season", "week", "gsis_id", "report_status", "game_type"]) for f in sorted(glob.glob(D + "injuries_*.csv"))])
    Q = Q[Q.game_type == "REG"]; Q = Q.assign(q=(Q.report_status == "Questionable").astype(float)).groupby(["season", "week", "gsis_id"], as_index=False).q.max()
    P = P.merge(Q, left_on=["season", "week", "player_id"], right_on=["season", "week", "gsis_id"], how="left"); P["q"] = P.q.fillna(0.0)
    return P
F0 = P0.FEATS; F1 = F0 + ["lost_use", "lost_share", "q"]
def fit(T, feats, stat):
    return HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=80, l2_regularization=1.0, random_state=0).fit(T[feats], T[stat].clip(lower=0))
def run():
    X = P0.load(); I = injuries(); res = {}
    for stat, (pos, use, thr) in P0.STATS.items():
        Pm = P0.build(X, stat); Pm = add_inj(Pm, X, stat, I); Pm = Pm[Pm.n_prior >= 4]
        elig = Pm[Pm.m >= thr].copy()
        rows = []
        for S in (2023, 2024, 2025, 2026):
            tr = Pm[(Pm.season < S - 2) & (Pm.n_prior >= 3)]
            cal = elig[(elig.season >= S - 2) & (elig.season <= S - 1)]; te = elig[elig.season == S]
            if len(te) == 0: continue
            m0, m1 = fit(tr, F0, stat), fit(tr, F1, stat)
            cal = cal.assign(mu0=m0.predict(cal[F0]), mu1=m1.predict(cal[F1]), mub=cal.m); te = te.assign(mu0=m0.predict(te[F0]), mu1=m1.predict(te[F1]), mub=te.m)
            # fixed-dist (v0 style): 2021-22 only, using the same models (dist fixed in time)
            fix = elig[(elig.season >= 2021) & (elig.season <= 2022)]
            fix = fix.assign(mu0=m0.predict(fix[F0]), mu1=m1.predict(fix[F1]), mub=fix.m)
            tabs = {k: P0.dist_table(cal[k].values, cal[stat].values) for k in ("mu0", "mu1", "mub")}
            tabf = {k: P0.dist_table(fix[k].values, fix[stat].values) for k in ("mu0", "mu1", "mub")} if S >= 2023 else None
            for r in te.itertuples():
                y = getattr(r, stat)
                for f in (0.8, 0.9, 1.0, 1.1, 1.25):
                    line = np.floor(r.mub * f) + .5
                    rows.append(dict(g=r.game_id, S=S, o=float(y > line),
                        base=P0.p_over(r.mub, line, tabs["mub"]), v0_fixed=P0.p_over(r.mu0, line, tabf["mu0"]), roll=P0.p_over(r.mu0, line, tabs["mu0"]),
                        inj_fixed=P0.p_over(r.mu1, line, tabf["mu1"]), inj_roll=P0.p_over(r.mu1, line, tabs["mu1"])))
        R = pd.DataFrame(rows); ll = lambda p: -(R.o * np.log(p) + (1 - R.o) * np.log(1 - p))
        L = {k: ll(R[k]) for k in ("base", "v0_fixed", "roll", "inj_fixed", "inj_roll")}
        print(f"\n== {stat}: props {len(R)}, games {R.g.nunique()}")
        games = R.g.values; ug, inv = np.unique(games, return_inverse=True)
        def boot(d):
            s = np.bincount(inv, weights=d.values, minlength=len(ug)); n = np.bincount(inv, minlength=len(ug)); rng = np.random.default_rng(0); b = []
            for _ in range(300):
                ix = rng.integers(0, len(ug), len(ug)); b.append(s[ix].sum() / n[ix].sum())
            return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
        for k in L: print(f"  ll {k:10s} {L[k].mean():.4f}")
        for a, b in (("base", "v0_fixed"), ("v0_fixed", "roll"), ("v0_fixed", "inj_fixed"), ("roll", "inj_roll"), ("base", "inj_roll"), ("v0_fixed", "inj_roll")):
            m, lo, hi = boot(L[a] - L[b]); print(f"  gain {b} vs {a}: {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
        for k in ("v0_fixed", "inj_roll"):
            R["bin"] = pd.cut(R[k], [0, .2, .35, .45, .55, .65, .8, 1]); print(f"  calibration {k}"); print(R.groupby("bin", observed=True).agg(n=("o", "size"), said=(k, "mean"), hit=("o", "mean")).round(3).to_string())
        res[stat] = {k: float(L[k].mean()) for k in L}
    json.dump(res, open(D + "eval_v1.json", "w"), indent=1)
if __name__ == "__main__": run()
