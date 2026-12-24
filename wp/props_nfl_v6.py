"""Props v6 (cycle 42): do play-by-play OPPONENT DEFENCE splits (pass EPA/dropback, sack rate, rush EPA/rush allowed, rolling last 8 games, shrunk to league) add to the v0 mean model
(which already has yards-allowed-to-position 'def_rel')? Same out-of-time design as v1: per S in 2023..2026 fit on seasons < S-2, distribution on S-2..S-1, test S; line at 0.8..1.25x rolling mean; log loss, game-clustered bootstrap.
Guesses written BEFORE running:
1. Passing yards: opp pass EPA allowed + sack rate add a little (gain >= 0.001 ll, CI excluding 0 not guaranteed). Defence quality is mostly in the spread/total already, so I expect small.
2. Rushing yards: opp rush EPA adds nothing (rushing outcomes are mostly usage/game script): gain CI crosses 0.
3. Receiving yards: opp pass EPA adds ~0 beyond def_rel.
4. If any gain it is largest for passing yards (QB faces the whole defence).
Usage: python3 -I wp/props_nfl_v6.py /tmp/claude-0/pbp"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingRegressor
def defence(d):
    cols = ["game_id", "season", "week", "season_type", "defteam", "qb_dropback", "sack", "epa", "rush_attempt", "pass_attempt", "play_type"]
    df = pd.concat([pd.read_csv(f, compression="gzip", usecols=lambda c: c in cols, low_memory=False) for f in sorted(glob.glob(d + "/pbp*.csv.gz"))])
    df = df[(df.season_type == "REG") & df.defteam.notna() & df.epa.notna()]
    pa = df[df.qb_dropback == 1].groupby(["game_id", "defteam"]).agg(pass_epa=("epa", "mean"), sack_rate=("sack", "mean"), nd=("epa", "size"))
    ru = df[(df.rush_attempt == 1)].groupby(["game_id", "defteam"]).agg(rush_epa=("epa", "mean"), nr=("epa", "size"))
    A = pa.join(ru).reset_index().merge(df[["game_id", "season", "week"]].drop_duplicates(), on="game_id"); A["t"] = A.season * 100 + A.week
    A = A.sort_values(["defteam", "t"]); out = []
    for c, n in (("pass_epa", "nd"), ("sack_rate", "nd"), ("rush_epa", "nr")):
        w = A[c] * A[n]; num = w.groupby(A.defteam).transform(lambda s: s.shift(1).rolling(8, min_periods=3).sum()); den = A[n].groupby(A.defteam).transform(lambda s: s.shift(1).rolling(8, min_periods=3).sum())
        lg = (A[c] * A[n]).sum() / A[n].sum(); k = 150.0  # shrink toward league with 150 plays
        A["o_" + c] = (num + lg * k) / (den + k); out.append("o_" + c)
    return A[["game_id", "defteam"] + out]
NEW = ["o_pass_epa", "o_sack_rate", "o_rush_epa"]
def fit(T, feats, stat): return HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=80, l2_regularization=1.0, random_state=0).fit(T[feats], T[stat].clip(lower=0))
def run(d):
    X = P0.load(); A = defence(d); F1 = P0.FEATS + NEW
    for stat, (pos, use, thr) in P0.STATS.items():
        Pm = P0.build(X, stat).merge(A, left_on=["game_id", "opponent_team"], right_on=["game_id", "defteam"], how="left"); Pm = Pm[Pm.n_prior >= 4]; elig = Pm[Pm.m >= thr]; rows = []
        for S in (2023, 2024, 2025, 2026):
            tr = Pm[(Pm.season < S - 2) & (Pm.n_prior >= 3)]; cal = elig[(elig.season >= S - 2) & (elig.season <= S - 1)].copy(); te = elig[elig.season == S].copy()
            if not len(te): continue
            m0, m1 = fit(tr, P0.FEATS, stat), fit(tr, F1, stat)
            cal["mu0"], cal["mu1"], cal["mub"] = m0.predict(cal[P0.FEATS]), m1.predict(cal[F1]), cal.m; te["mu0"], te["mu1"], te["mub"] = m0.predict(te[P0.FEATS]), m1.predict(te[F1]), te.m
            tb = {k: P0.dist_table(cal[k].values, cal[stat].values) for k in ("mu0", "mu1", "mub")}
            for r in te.itertuples():
                y = getattr(r, stat)
                for f in (.8, .9, 1.0, 1.1, 1.25):
                    line = np.floor(r.mub * f) + .5; rows.append(dict(g=r.game_id, o=float(y > line), base=P0.p_over(r.mub, line, tb["mub"]), v0=P0.p_over(r.mu0, line, tb["mu0"]), v6=P0.p_over(r.mu1, line, tb["mu1"])))
        R = pd.DataFrame(rows); L = {k: -(R.o * np.log(R[k]) + (1 - R.o) * np.log(1 - R[k])) for k in ("base", "v0", "v6")}
        ug, inv = np.unique(R.g.values, return_inverse=True); n = np.bincount(inv)
        def boot(x):
            s = np.bincount(inv, weights=x.values); rng = np.random.default_rng(0); b = [s[i].sum() / n[i].sum() for i in (rng.integers(0, len(ug), len(ug)) for _ in range(300))]
            return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
        print(f"== {stat}: props {len(R)} games {len(ug)} | ll base {L['base'].mean():.4f} v0 {L['v0'].mean():.4f} v6 {L['v6'].mean():.4f}")
        for a, b in (("v0", "v6"), ("base", "v6")): m, lo, hi = boot(L[a] - L[b]); print(f"  gain {b} vs {a}: {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
if __name__ == "__main__": run(sys.argv[1])
