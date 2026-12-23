"""NFL player-prop simulator (paper research). Learn a mean for a player's stat from play-by-play-derived weekly stats, turn it into a full distribution
(empirical, by predicted-mean bucket), simulate 10,000 games per prop, and GRADE ITSELF out of time against a naive baseline.
Usage:  python3 wp/props_nfl.py eval              (fit <=2020, distribution 2021-22, test 2023+)
        python3 wp/props_nfl.py query "Name" stat line [team_implied_pts] [opp_team]
Data: nflverse stats_player_week_YYYY.csv + nfldata games.csv, expected in /tmp/props (downloaded by wp/props_fetch.sh)."""
import sys, glob, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
D = "/tmp/props/"
STATS = {  # stat: (positions, usage column, eligible min mean)
    "receiving_yards": (("WR", "TE", "RB"), "targets", 20.0),
    "rushing_yards": (("RB", "QB"), "carries", 20.0),
    "passing_yards": (("QB",), "attempts", 150.0),
}
def load():
    X = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(D + "stats_player_week_*.csv"))], ignore_index=True)
    X = X[X.season_type == "REG"].sort_values(["season", "week"]).reset_index(drop=True)
    G = pd.read_csv(D + "games.csv", usecols=["game_id", "home_team", "away_team", "spread_line", "total_line"])
    X = X.merge(G, on="game_id", how="left")
    X["is_home"] = (X.team == X.home_team).astype(float)
    sp = np.where(X.is_home == 1, X.spread_line, -X.spread_line)                 # spread_line > 0 means home favoured
    X["imp_pts"] = X.total_line / 2 + sp / 2; X["opp_imp"] = X.total_line / 2 - sp / 2; X["spread"] = sp
    X["t"] = X.season * 100 + X.week
    return X
def build(X, stat):
    pos, use, thr = STATS[stat]; P = X[X.position.isin(pos)].copy()
    P = P.sort_values(["player_id", "t"]); g = P.groupby("player_id")
    for col, nm in ((stat, "m"), (use, "u")):
        P[nm] = g[col].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())
    P["m_fast"] = g[stat].transform(lambda s: s.shift(1).ewm(halflife=2, min_periods=1).mean())
    P["n_prior"] = g.cumcount()
    P["ypu"] = P.m / P.u.clip(lower=0.5)
    # opponent defence: yards allowed to this position group, rolling over that defence's last 8 games, relative to league mean
    A = P.groupby(["game_id", "opponent_team", "t"], as_index=False)[stat].sum().rename(columns={stat: "allowed", "opponent_team": "def"})
    A = A.sort_values(["def", "t"]); A["def_roll"] = A.groupby("def").allowed.transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())
    lg = A.groupby(A.t // 100).allowed.mean(); A["def_rel"] = A.def_roll / A.t.floordiv(100).map(lg)
    P = P.merge(A[["game_id", "def", "def_rel"]], left_on=["game_id", "opponent_team"], right_on=["game_id", "def"], how="left")
    P["pos_n"] = P.position.map({p: i for i, p in enumerate(pos)})
    return P
FEATS = ["m", "m_fast", "u", "ypu", "n_prior", "imp_pts", "opp_imp", "spread", "is_home", "def_rel", "pos_n", "week"]
def fit_mean(P, stat, tmax):
    pos, use, thr = STATS[stat]; T = P[(P.t <= tmax) & (P.n_prior >= 3)]
    return HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=80, l2_regularization=1.0, random_state=0).fit(T[FEATS], T[stat].clip(lower=0))
def dist_table(mu, y, nb=8):
    q = np.quantile(mu, np.linspace(0, 1, nb + 1)); q[0], q[-1] = -1, 1e9; ids = np.digitize(mu, q[1:-1]); r = y / np.maximum(mu, 1e-6)
    return q[1:-1], [np.sort(r[ids == i]) for i in range(nb)]
def p_over(mu, line, tab):
    cut, R = tab; i = int(np.digitize(mu, cut)); r = R[i]; k = len(r) - np.searchsorted(r, line / max(mu, 1e-6), side="right")   # share of simulated ratios above line/mu
    return float(np.clip((k + 0.5) / (len(r) + 1), 0.003, 0.997))
def simulate(mu, tab, n=10000, seed=0):
    cut, R = tab; r = R[int(np.digitize(mu, cut))]; return np.random.default_rng(seed).choice(r, n) * mu
def evaluate():
    X = load(); out = {}
    for stat, (pos, use, thr) in STATS.items():
        P = build(X, stat); P = P[(P.n_prior >= 4) & (P.m >= thr)].copy()
        model = fit_mean(build(X, stat), stat, 202022 - 200)             # mean model fit on <= 2020 week 22
        P["mu"] = model.predict(P[FEATS]); P["mu_b"] = P.m
        cal = P[(P.t > 202022) & (P.t <= 202222)]; te = P[P.t > 202300]
        tab_m, tab_b = dist_table(cal.mu.values, cal[stat].values), dist_table(cal.mu_b.values, cal[stat].values)
        rows = []
        for r in te.itertuples():
            y = getattr(r, stat)
            for f in (0.8, 0.9, 1.0, 1.1, 1.25):
                line = np.floor(r.mu_b * f) + 0.5
                if abs(y - line) < 1e-9: continue
                rows.append((p_over(r.mu, line, tab_m), p_over(r.mu_b, line, tab_b), float(y > line), f))
        R = pd.DataFrame(rows, columns=["pm", "pb", "o", "f"])
        ll = lambda p, o: -(o * np.log(p) + (1 - o) * np.log(1 - p)).mean(); br = lambda p, o: ((p - o) ** 2).mean()
        g = te.assign(se_m=(te.mu - te[stat]) ** 2, se_b=(te.mu_b - te[stat]) ** 2)
        # game-clustered bootstrap of the log-loss gain
        Rr = R.copy(); Rr["g"] = np.repeat(np.arange(len(te)), 5)[: len(Rr)] if len(Rr) == len(te) * 5 else 0
        d = (-(Rr.o * np.log(Rr.pb) + (1 - Rr.o) * np.log(1 - Rr.pb))) - (-(Rr.o * np.log(Rr.pm) + (1 - Rr.o) * np.log(1 - Rr.pm)))
        bs = [d.sample(frac=1, replace=True, random_state=s).mean() for s in range(200)]
        out[stat] = dict(n_rows=len(te), n_props=len(R), rmse_model=float(np.sqrt(g.se_m.mean())), rmse_base=float(np.sqrt(g.se_b.mean())), ll_model=float(ll(R.pm, R.o)), ll_base=float(ll(R.pb, R.o)), gain=float(d.mean()), gain_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], brier_model=float(br(R.pm, R.o)), brier_base=float(br(R.pb, R.o)))
        print(f"\n{stat}: test rows {len(te)}, props {len(R)} | RMSE model {out[stat]['rmse_model']:.2f} vs baseline {out[stat]['rmse_base']:.2f} | log loss model {out[stat]['ll_model']:.4f} vs base {out[stat]['ll_base']:.4f} | gain {out[stat]['gain']:+.4f} CI {out[stat]['gain_ci'][0]:+.4f}..{out[stat]['gain_ci'][1]:+.4f}")
        R["bin"] = pd.cut(R.pm, [0, .2, .35, .45, .55, .65, .8, 1]); print((R.groupby("bin", observed=True).agg(n=("o", "size"), said=("pm", "mean"), hit=("o", "mean")).round(3)).to_string())
    json.dump(out, open("/tmp/props/eval.json", "w"), indent=1); return out
if __name__ == "__main__":
    if sys.argv[1] == "eval": evaluate()
