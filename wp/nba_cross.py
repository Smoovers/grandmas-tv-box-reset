"""NBA cross-sport tests of ideas that were proven/dismissed in football (paper research). Data: /tmp/nbap/pb*.parquet (ESPN box scores via release, 2022-2027). Fit <=2024, test 2025-27 regular season,
game-clustered bootstrap (negative delta = the new thing helps).
 A returning players: how wrong is a last-10 average in the first games back after missing 5+ team games? does a correction fix it out of time?
 B averaging window: which EWM half-life predicts next-game pts/reb/ast best
 C low-sample shrinkage: players with few games, own mean vs baseline blend
 D usage inputs (FGA/FTA/3PA/TOV EWM) added to a points mean model
Usage: python3 -I wp/nba_cross.py   -> data/nba_cross_results.json"""
import glob, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H
rng = np.random.default_rng(2); R = {}
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/tmp/nbap/pb20*.parquet")) if "new" not in f], ignore_index=True); d = d[d.season_type == 2].copy()
d["game_date"] = pd.to_datetime(d.game_date); d["min"] = pd.to_numeric(d.minutes, errors="coerce")
for c in ["points", "rebounds", "assists", "three_point_field_goals_made", "field_goals_attempted", "free_throws_attempted", "three_point_field_goals_attempted", "turnovers"]: d[c] = pd.to_numeric(d[c], errors="coerce")
tg = d.drop_duplicates(["team_id", "game_id"])[["team_id", "game_id", "game_date", "season"]].sort_values(["team_id", "game_date"]); tg["tn"] = tg.groupby(["team_id", "season"]).cumcount()
p = d[(d.did_not_play == False) & (d["min"] > 0)].merge(tg[["team_id", "game_id", "tn"]], on=["team_id", "game_id"]).sort_values(["athlete_id", "game_date"]).reset_index(drop=True)
g = p.groupby(["athlete_id", "season"]); p["gap"] = g.tn.diff().fillna(1) - 1          # team games missed since last appearance (same season)
p["ret"] = (p.gap >= 5).astype(int); p["since_ret"] = 0
# games since return (0 = first game back)
run = []; last = None
for aid, ssn, r in zip(p.athlete_id, p.season, p.ret):
    key = (aid, ssn); c = (0 if r else (run[-1][1] + 1 if (run and run[-1][0] == key) else 99)); run.append((key, c))
p["since_ret"] = [c for _, c in run]
STATS = {"points": "pts", "rebounds": "reb", "assists": "ast", "three_point_field_goals_made": "tpm"}
def ewm(col, hl): return p.groupby("athlete_id")[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=3).mean())
p["n_prior"] = p.groupby("athlete_id").cumcount(); p["min10"] = p.groupby("athlete_id")["min"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
for c, k in STATS.items(): p[k + "10"] = p.groupby("athlete_id")[c].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
ok = p[(p.n_prior >= 15) & (p.min10 >= 12)]; tr = ok[ok.season <= 2025]; te = ok[ok.season >= 2026]       # season is the ending year here: 2026 = 2025-26
print("rows train", len(tr), "test", len(te), "return games in test", int((te.ret == 1).sum()), flush=True)
def boot(a, b, dd, n=600):
    t = pd.DataFrame({"g": dd.game_id.values, "x": a - b}).groupby("g").x.agg(["sum", "count"]); s, c = t["sum"].values, t["count"].values; o = []
    for _ in range(n): i = rng.integers(0, len(s), len(s)); o.append(s[i].sum() / c[i].sum())
    return [round(float(np.mean(a - b)), 4), round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4)]
# ---- A returning players
A = {}
for lab, mask in (("normal", te.ret == 0), ("first_back", te.since_ret == 0), ("2nd_3rd_back", te.since_ret.between(1, 2)), ("4th_8th_back", te.since_ret.between(3, 7))):
    s = te[mask]; A[lab] = dict(n=len(s), minutes_vs_last10=round(float((s["min"] - s.min10).mean()), 2), **{k + "_vs_last10": round(float((s[c] - s[k + "10"]).mean()), 2) for c, k in STATS.items()})
R["A_return_bias"] = A
# correction fitted on train: ratio of actual to last10 in first 3 games back, by stat
fac = {}; trb = tr[tr.since_ret.between(0, 2)]
for c, k in STATS.items(): fac[k] = round(float(trb[c].mean() / trb[k + "10"].mean()), 3)
fac["min"] = round(float(trb["min"].mean() / trb.min10.mean()), 3); R["A_factor_first3_back_train"] = dict(n_train=len(trb), **fac)
tb = te[te.since_ret.between(0, 2)]
for c, k in STATS.items():
    base = (tb[c] - tb[k + "10"]) ** 2; fix = (tb[c] - tb[k + "10"] * fac[k]) ** 2; R[f"A_{k}_mse_fix_vs_last10_first3_back"] = dict(n=len(tb), delta=boot(fix.values, base.values, tb))
# ---- B averaging window
B = {}
for c, k in STATS.items():
    errs = {}
    for hl in (2, 4, 8, 16, 32):
        pr = ewm(c, hl); m = (p.index.isin(te.index)); errs[hl] = round(float(np.sqrt(((p.loc[m, c] - pr[m]) ** 2).mean())), 3)
    errs["roll10"] = round(float(np.sqrt(((te[c] - te[k + "10"]) ** 2).mean())), 3); B[k] = errs
R["B_rmse_by_window"] = B; print(R["B_rmse_by_window"], flush=True)
# ---- C low-sample shrinkage: players with 3..14 prior games this career-in-data, minutes >=12
lo = p[(p.n_prior.between(3, 14)) & (p.min10 >= 12)]; lte = lo[lo.season >= 2026]; ltr = lo[lo.season <= 2025]
C = {}
for c, k in STATS.items():
    per_min = (ltr[c].sum() / ltr["min"].sum()); res = {}
    for kk in (0, 3, 6, 12, 30, 1000):
        base = per_min * lte.min10; own = lte[k + "10"]; w = lte.n_prior.clip(upper=10); pred = (own * w + base * kk) / (w + kk) if kk < 1000 else base
        res[str(kk)] = round(float(np.sqrt(((lte[c] - pred) ** 2).mean())), 3)
    C[k] = dict(n=len(lte), **res)
R["C_lowsample_rmse_by_prior_weight_k"] = C; print(C, flush=True)
# ---- D usage inputs for points
for c, nm in [("field_goals_attempted", "fga"), ("free_throws_attempted", "fta"), ("three_point_field_goals_attempted", "tpa"), ("turnovers", "tov"), ("points", "pts"), ("min", "mn")]: p[nm + "_e"] = ewm(c, 8)
p["home"] = (p.home_away == "home").astype(float); p["starter_f"] = p.starter.astype(float)
okd = p[(p.n_prior >= 15) & (p.min10 >= 12)]; trd, ted = okd[okd.season <= 2025], okd[okd.season >= 2026]
dev = lambda y, m: 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m))
def fitp(f, y="points"): return H(loss="poisson", max_iter=250, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=5.0, random_state=0).fit(trd[f], trd[y])
f0 = ["pts_e", "mn_e", "home", "starter_f"]; f1 = f0 + ["fga_e", "fta_e", "tpa_e", "tov_e"]
m0, m1 = fitp(f0), fitp(f1); l0, l1 = np.clip(m0.predict(ted[f0]), .1, None), np.clip(m1.predict(ted[f1]), .1, None)
R["D_usage_inputs_for_points_deviance"] = dict(base=round(float(dev(ted.points.values, l0).mean()), 4), with_usage=round(float(dev(ted.points.values, l1).mean()), 4), delta=boot(dev(ted.points.values, l1), dev(ted.points.values, l0), ted))
for st in (2022, 2023, 2024):      # history length: fit start year
    s = okd[(okd.season >= st) & (okd.season <= 2025)]; mm = H(loss="poisson", max_iter=250, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=5.0, random_state=0).fit(s[f1], s.points); l = np.clip(mm.predict(ted[f1]), .1, None)
    R[f"D_train_from_{st}_vs_2022"] = dict(dev=round(float(dev(ted.points.values, l).mean()), 4), delta=boot(dev(ted.points.values, l), dev(ted.points.values, l1), ted))
print({k: v for k, v in R.items() if k.startswith("D_")}, flush=True)
json.dump(R, open("data/nba_cross_results.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in R.items() if k.startswith("A_")}, default=str)[:3000])
