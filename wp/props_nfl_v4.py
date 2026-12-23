"""Props v4: anytime-TD prop with red-zone / goal-line usage from nflverse pbp (v3 had only weekly totals). Out of time: test S in 2023..2026, trained on seasons < S. Game-clustered bootstrap.
Guesses written BEFORE running:
 1. Goal-line (yardline_100<=5) carries share predicts RB TDs: an RB averaging >=2 goal-line carries a game scores >=60%; 
 2. Adding rolling RZ/goal-line carries + RZ targets to v3 features improves OOT log loss by >=0.003 (CI above 0).
 3. It fixes the top bin: the >0.5 bin (v3 said 55 / hit 64) gets within 5 pts.
 4. WR/TE: RZ targets (<=20) matter more than total targets: RZ-target rate per target for TEs >= 1.3x that of WRs... i.e. TE share of RZ targets > share of all targets.
 5. QB rushing TD rate is driven by goal-line QB sneaks: QBs with >=0.5 goal-line carries/game score a rush TD >= 30%.
Usage: sh wp/props_fetch.sh; fetch pbp<year>.csv.gz into /tmp/pbp (see log); python3 wp/props_nfl_v4.py"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingClassifier
cols = ["season", "week", "season_type", "play_type", "yardline_100", "rusher_player_id", "receiver_player_id", "pass_attempt", "rush_attempt", "game_id"]
pb = pd.concat([pd.read_csv(f, compression="gzip", usecols=lambda c: c in cols, low_memory=False) for f in sorted(glob.glob("/tmp/pbp/pbp*.csv.gz"))])
pb = pb[(pb.season_type == "REG") & pb.play_type.isin(["run", "pass"])]
r = pb[(pb.play_type == "run") & pb.rusher_player_id.notna()].assign(pid=lambda d: d.rusher_player_id)
t = pb[(pb.play_type == "pass") & pb.receiver_player_id.notna()].assign(pid=lambda d: d.receiver_player_id)
agg = lambda d, m, nm: d[m].groupby(["pid", "season", "week"]).size().rename(nm)
RZ = pd.concat([agg(r, r.yardline_100 <= 20, "rz_car"), agg(r, r.yardline_100 <= 5, "gl_car"), agg(t, t.yardline_100 <= 20, "rz_tgt"), agg(t, t.yardline_100 <= 10, "gl_tgt")], axis=1).fillna(0).reset_index().rename(columns={"pid": "player_id"})
X = P0.load(); X = X[X.position.isin(["QB", "RB", "WR", "TE"])].merge(RZ, on=["player_id", "season", "week"], how="left")
for c in ("rz_car", "gl_car", "rz_tgt", "gl_tgt"): X[c] = X[c].fillna(0)
X = X.sort_values(["player_id", "t"]).copy()
X["td"] = ((X.rushing_tds.fillna(0) + X.receiving_tds.fillna(0)) >= 1).astype(float)
g = X.groupby("player_id")
for c, n in (("td", "tdr"), ("carries", "car"), ("targets", "tgt"), ("rushing_tds", "rtd"), ("receiving_tds", "retd"), ("rz_car", "rzc"), ("gl_car", "glc"), ("rz_tgt", "rzt"), ("gl_tgt", "glt")):
    X[n] = g[c].transform(lambda s: s.shift(1).ewm(halflife=6, min_periods=1).mean())
X["tdr_f"] = g.td.transform(lambda s: s.shift(1).ewm(halflife=2.5, min_periods=1).mean())
X["rzc_f"] = g.rz_car.transform(lambda s: s.shift(1).ewm(halflife=2.5, min_periods=1).mean())
X["n_prior"] = g.cumcount(); X["pos_n"] = X.position.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3}); X["touch"] = X.car.fillna(0) + X.tgt.fillna(0)
X = X[(X.n_prior >= 4) & (X.touch >= 2.0)].copy()
FB = ["tdr", "tdr_f", "car", "tgt", "rtd", "retd", "pos_n", "week", "imp_pts", "opp_imp", "spread", "is_home"]; FC = FB + ["rzc", "glc", "rzt", "glt", "rzc_f"]
print("G1 RB glc>=2:", X[(X.position == "RB") & (X.glc >= 2)].td.agg(["mean", "size"]).round(3).to_dict(), " RB glc 1-2:", X[(X.position == "RB") & (X.glc.between(1, 2, inclusive="left"))].td.agg(["mean", "size"]).round(3).to_dict(), " RB glc<1:", X[(X.position == "RB") & (X.glc < 1)].td.agg(["mean", "size"]).round(3).to_dict())
q = X[(X.position == "QB") & (X.glc >= 0.5)]; print("G5 QB glc>=0.5: rush-TD rate", round((q.rushing_tds.fillna(0) >= 1).mean(), 3), "any TD", round(q.td.mean(), 3), "n", len(q))
p = X[X.position.isin(["WR", "TE"])]; print("G4 TE share of RZ tgt:", round(p[p.position == "TE"].rz_tgt.sum() / p.rz_tgt.sum(), 3), "of all tgt:", round(p[p.position == "TE"].targets.sum() / p.targets.sum(), 3), "| TD rate per RZ tgt TE/WR:", round(p[p.position == "TE"].receiving_tds.sum() / max(p[p.position == "TE"].rz_tgt.sum(), 1), 3), round(p[p.position == "WR"].receiving_tds.sum() / max(p[p.position == "WR"].rz_tgt.sum(), 1), 3))
rows = []
for S in (2023, 2024, 2025, 2026):
    tr = X[X.season < S]; te = X[X.season == S]
    if len(te) == 0: continue
    mk = lambda f: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_depth=3, min_samples_leaf=150, l2_regularization=2.0, random_state=0).fit(tr[f], tr.td)
    rows.append(pd.DataFrame(dict(g=te.game_id.values, S=S, o=te.td.values, B=mk(FB).predict_proba(te[FB])[:, 1], C=mk(FC).predict_proba(te[FC])[:, 1], pos=te.position.values)))
R = pd.concat(rows); ll = lambda p: -(R.o * np.log(p.clip(.005, .995)) + (1 - R.o) * np.log(1 - p.clip(.005, .995)))
L = {k: ll(R[k]) for k in ("B", "C")}; ug, inv = np.unique(R.g.values, return_inverse=True)
def boot(d):
    s = np.bincount(inv, weights=d.values, minlength=len(ug)); n = np.bincount(inv, minlength=len(ug)); rng = np.random.default_rng(0); b = []
    for _ in range(400):
        ix = rng.integers(0, len(ug), len(ug)); b.append(s[ix].sum() / n[ix].sum())
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
print(f"\nn={len(R)} games={len(ug)}; ll v3 {L['B'].mean():.4f} v4 {L['C'].mean():.4f}"); m, lo, hi = boot(L["B"] - L["C"]); print(f"gain v4 vs v3 {m:+.4f} CI {lo:+.4f}..{hi:+.4f}")
for S in (2023, 2024, 2025, 2026):
    k = R.S == S; print(f"  S={S} n={k.sum()} v3 {L['B'][k].mean():.4f} v4 {L['C'][k].mean():.4f}")
for k in ("B", "C"):
    R["bin"] = pd.cut(R[k], [0, .1, .2, .3, .4, .5, .7, 1]); print(k); print(R.groupby("bin", observed=True).agg(n=("o", "size"), said=(k, "mean"), hit=("o", "mean")).round(3).to_string())
