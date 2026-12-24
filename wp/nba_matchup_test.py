"""Does pace / position-by-position matchup help NBA player props? usage: python3 -I wp/nba_matchup_test.py /tmp/nbap
Simplified base (no injury feature) vs base+pace vs base+posmatchup vs base+both. fit <=2024, NB dispersion fit on 2025, test 2026+2027. Poisson deviance + rung Brier, game-clustered bootstrap CI."""
import sys, numpy as np, pandas as pd
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor as H
D = sys.argv[1]; rng = np.random.default_rng(0)
d = pd.concat([pd.read_parquet(f"{D}/pb{y}.parquet") for y in range(2021, 2028) if __import__("os").path.exists(f"{D}/pb{y}.parquet")])
d = d[(d.season_type == 2) & (d.did_not_play == False) & (d.minutes > 0)].copy(); d["game_date"] = pd.to_datetime(d.game_date)
d = d.sort_values(["game_date", "game_id"]).reset_index(drop=True)
print("seasons", sorted(d.season.unique()), "rows", len(d), "pos", d.athlete_position_abbreviation.value_counts().head(8).to_dict())
d["g"] = d.athlete_position_abbreviation.map(lambda a: "C" if a == "C" else ("G" if a in ("G", "PG", "SG") else "F"))
STATS = dict(points="points", rebounds="rebounds", assists="assists")
# team-game table: pace, ratings, positional production
t = d.groupby(["game_id", "team_id", "game_date", "season"]).agg(pts=("points", "sum"), opp=("opponent_team_score", "first"), fga=("field_goals_attempted", "sum"), fta=("free_throws_attempted", "sum"), orb=("offensive_rebounds", "sum"), tov=("turnovers", "sum")).reset_index()
t["poss"] = t.fga + 0.44 * t.fta - t.orb + t.tov; t = t.sort_values(["team_id", "game_date"])
gt = t.groupby("team_id")
for c in ("poss", "pts", "opp"): t[c + "10"] = gt[c].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
t["ortg10"] = t.pts10 / t.poss10 * 100; t["drtg10"] = t.opp10 / t.poss10 * 100
T = t.merge(t[["game_id", "team_id", "poss10", "ortg10", "drtg10", "pts10", "opp10"]].rename(columns=lambda c: c if c == "game_id" else "o_" + c), left_on=["game_id"], right_on=["game_id"]); T = T[T.team_id != T.o_team_id]
T["pace_e"] = (T.poss10 + T.o_poss10) / 2
# positional allowed: production of opposing group-g players vs defense team, rolling 15
prod = d.groupby(["game_id", "team_id", "g"])[list(STATS.values())].sum().reset_index()
tm = d[["game_id", "team_id", "opponent_team_id"]].drop_duplicates()
al = prod.merge(tm, on=["game_id", "team_id"]).rename(columns={"team_id": "off_team", "opponent_team_id": "def_team"}); al = al.merge(d[["game_id", "game_date"]].drop_duplicates("game_id"), on="game_id").sort_values(["def_team", "g", "game_date"])
for c in STATS.values(): al["al_" + c] = al.groupby(["def_team", "g"])[c].transform(lambda s: s.shift(1).rolling(15, min_periods=6).mean())
al = al.rename(columns={"def_team": "opponent_team_id"})[["game_id", "opponent_team_id", "g"] + ["al_" + c for c in STATS.values()]]
# player features
d = d.sort_values(["athlete_id", "game_date"]); gp = d.groupby("athlete_id")
d["rest"] = gp.game_date.diff().dt.days.clip(upper=10); d["gp"] = gp.cumcount()
d["start"] = d.starter.astype(float); d["home"] = (d.home_away == "home").astype(int)
for k, c in (("m", "minutes"),): d["m10"] = gp[c].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean()); d["m3"] = gp[c].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()); d["m_ewm"] = gp[c].transform(lambda s: s.shift(1).ewm(span=8).mean())
d["start_r"] = gp.start.transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
for k, c in STATS.items():
    d[k + "_a10"] = gp[c].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean()); d[k + "_a30"] = gp[c].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean()); d[k + "_ewm"] = gp[c].transform(lambda s: s.shift(1).ewm(span=10).mean())
    d[k + "_pm"] = gp[c].transform(lambda s: s.shift(1).rolling(20, min_periods=5).sum()) / gp.minutes.transform(lambda s: s.shift(1).rolling(20, min_periods=5).sum())
d = d.merge(T[["game_id", "team_id", "ortg10", "drtg10", "poss10", "o_poss10", "o_ortg10", "o_drtg10", "pace_e", "pts10", "o_opp10", "opp10", "o_pts10"]], on=["game_id", "team_id"], how="left")
d = d.merge(al, on=["game_id", "opponent_team_id", "g"], how="left")
d["off10"] = d.pts10; d["opp_def10"] = d.o_opp10; d["opp_off10"] = d.o_pts10; d["pos_g"] = (d.g == "G").astype(int); d["pos_c"] = (d.g == "C").astype(int)
for c in STATS.values(): d["al_rel_" + c] = d["al_" + c] / d.groupby(["season", "g"])["al_" + c].transform("mean")
BASE = ["gp", "rest", "m_ewm", "m10", "m3", "start_r", "home", "pos_g", "pos_c", "off10", "opp_def10", "opp_off10"]
PACE = ["pace_e", "poss10", "o_poss10", "o_ortg10", "o_drtg10"]
d = d.dropna(subset=["m_ewm", "m10", "start_r", "pace_e"] + ["points_a10", "rebounds_a10", "assists_a10"]).reset_index(drop=True)
tr, va, te = d[d.season <= 2024], d[d.season == 2025], d[d.season >= 2026]; print("train", len(tr), "val", len(va), "test", len(te), "games test", te.game_id.nunique())
def dev(y, mu): mu = np.maximum(mu, 1e-3); return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))
def mk(): return H(loss="poisson", max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
RUNG = dict(points=[5, 10, 15, 20, 25, 30], rebounds=[2, 4, 6, 8, 10, 12], assists=[2, 4, 6, 8, 10])
def falpha(y, mu): return max(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-3)
def brier(y, mu, al, rungs):
    n = 1 / al; out = []
    for L in rungs:
        p = nbinom.sf(L - 1, n, n / (n + mu)); out.append((p - (y >= L)) ** 2)
    return np.mean(out, axis=0)
def boot(g, diff):
    s = pd.DataFrame(dict(g=g, d=diff)).groupby("g").d.agg(["sum", "count"]); a, b = s["sum"].values, s["count"].values; idx = rng.integers(0, len(a), (1000, len(a)))
    m = a[idx].sum(1) / b[idx].sum(1); return float(a.sum() / b.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
for k, c in STATS.items():
    V = {"base": BASE + [k + "_a10", k + "_ewm", k + "_a30", k + "_pm"]}
    V["+pace"] = V["base"] + PACE; V["+posmatch"] = V["base"] + ["al_" + c, "al_rel_" + c]; V["+both"] = V["+pace"] + ["al_" + c, "al_rel_" + c]
    res = {}
    for n, fs in V.items():
        m = mk().fit(tr[fs], tr[c]); mv = m.predict(va[fs]); q = np.quantile(mv, [1 / 3, 2 / 3]); tv = np.digitize(mv, q)
        al = [falpha(va[c].values[tv == i], mv[tv == i]) for i in range(3)]; mt = m.predict(te[fs]); tt = np.digitize(mt, q); alt = np.array(al)[tt]
        res[n] = dict(dev=dev(te[c].values, mt), br=brier(te[c].values, mt, alt, RUNG[k]))
    print(f"\n== {k}: Poisson deviance (lower better) and rung Brier; gain = base - variant (positive = helps), 95% CI by game")
    print(f"base dev {res['base']['dev'].mean():.4f} brier {res['base']['br'].mean():.5f}")
    for n in ("+pace", "+posmatch", "+both"):
        a = boot(te.game_id.values, res["base"]["dev"] - res[n]["dev"]); b = boot(te.game_id.values, res["base"]["br"] - res[n]["br"])
        print(f"{n:10s} dev gain {a[0]:+.4f} [{a[1]:+.4f},{a[2]:+.4f}]  brier gain {b[0]:+.5f} [{b[1]:+.5f},{b[2]:+.5f}]")
# game totals: plain last-10 total vs pace x efficiency
G = T[(T.season >= 2026)].dropna(subset=["pace_e", "ortg10", "o_ortg10"]).drop_duplicates("game_id").copy(); G["act"] = G.pts + G.opp
G["plain"] = (G.pts10 + G.opp10 + G.o_pts10 + G.o_opp10) / 2
G["pe"] = G.pace_e * ((G.ortg10 + G.o_drtg10) / 2 + (G.o_ortg10 + G.drtg10) / 2) / 100
for c in ("plain", "pe"): print(f"total {c}: rmse {np.sqrt(((G.act - G[c]) ** 2).mean()):.2f} bias {(G.act - G[c]).mean():+.2f} n {len(G)}")
e1, e2 = (G.act - G.plain) ** 2, (G.act - G.pe) ** 2; print("total rmse^2 gain (plain - pace):", boot(G.game_id.values, (e1 - e2).values))
