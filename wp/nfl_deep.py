"""NFL deep-data tests (paper research). Uses nflverse play-by-play 1999-2026 (/tmp/pbp/p<year>.parquet, see wp/pbp_fetch.py) + games.csv.
Every idea is tested OUT OF TIME (fit <=2024, test 2025-26) with a game-clustered bootstrap, and is kept or dismissed on the result.
 1  red-zone / goal-line usage added to the anytime-TD model
 2  more history (train from 1999/2006/2012/2016)
 3  weather (wind, temp, dome) in the TD and team-scoring models
 4  team scoring environment: offensive TDs, pass TDs, 'both teams score' (Poisson, dispersion checked)
 5  classic betting angles on totals/spreads, split halves (1999-2012 vs 2013-2026), -110 breakeven 52.4%, count the tries
 6  new-starter QBs: own-starts average vs league baseline vs shrunk blend (the McKee problem)
Usage: python3 -I wp/nfl_deep.py [away home fav_margin_for_away total]    writes data/nfl_deep_results.json"""
import sys, glob, json, numpy as np, pandas as pd
from scipy.stats import poisson, binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
rng = np.random.default_rng(1); R = {}
away, home, favm, tot = (sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else ("HOU", "PHI", 7.5, 36.0)
G = pd.read_csv("/tmp/props/games.csv"); G = G[G.game_type == "REG"].copy()
PB = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/tmp/pbp/p*.parquet"))], ignore_index=True); PB = PB[(PB.season_type == "REG") & PB.posteam.notna()]
PB = PB[((PB["pass"] == 1) | (PB["rush"] == 1)) & (PB.two_point_attempt.fillna(0) != 1)].copy()
PB["rz"] = (PB.yardline_100 <= 20).astype(int); PB["gl"] = (PB.yardline_100 <= 5).astype(int); PB["isp"] = (PB["pass"] == 1).astype(int)
print("plays", len(PB), flush=True)
# ---------- tables
rs = PB[(PB["rush"] == 1) & PB.rusher_player_id.notna()].groupby(["game_id", "posteam", "rusher_player_id"]).agg(car=("rush", "sum"), rz_car=("rz", "sum"), gl_car=("gl", "sum"), rtd=("rush_touchdown", "sum")).reset_index().rename(columns={"rusher_player_id": "pid"})
ts = PB[(PB["pass"] == 1) & PB.receiver_player_id.notna()].groupby(["game_id", "posteam", "receiver_player_id"]).agg(tgt=("pass", "sum"), rz_tgt=("rz", "sum"), gl_tgt=("gl", "sum"), ctd=("pass_touchdown", "sum")).reset_index().rename(columns={"receiver_player_id": "pid"})
PG = rs.merge(ts, on=["game_id", "posteam", "pid"], how="outer").fillna(0)
TG = PB.groupby(["game_id", "posteam"]).agg(t_rz_rush=("rz", lambda s: 0), plays=("rush", "size")).reset_index()[["game_id", "posteam"]]
rzr = PB[PB.rz == 1].groupby(["game_id", "posteam"]).agg(t_rz_plays=("rz", "size"), t_rz_pass=("isp", "sum"), t_rz_rush=("isp", lambda s: (1 - s).sum())).reset_index()
gl_ = PB[PB.gl == 1].groupby(["game_id", "posteam"]).agg(t_gl_plays=("gl", "size"), t_gl_pass=("isp", "sum")).reset_index()
tdn = PB.groupby(["game_id", "posteam"]).agg(t_ptd=("pass_touchdown", "sum"), t_rtd=("rush_touchdown", "sum"), t_plays=("rz", "size"), t_pass=("isp", "sum")).reset_index()
TG = tdn.merge(rzr, on=["game_id", "posteam"], how="left").merge(gl_, on=["game_id", "posteam"], how="left").fillna(0)
for c in ["car", "tgt", "rz_car", "rz_tgt", "gl_car", "gl_tgt"]: pass
PG = PG.merge(TG, on=["game_id", "posteam"], how="left")
PG["rz_share"] = (PG.rz_car + PG.rz_tgt) / PG.t_rz_plays.clip(lower=1); PG["gl_share"] = (PG.gl_car + PG.gl_tgt) / PG.t_gl_plays.clip(lower=1)
PG["td"] = PG.rtd + PG.ctd; PG["any_td"] = (PG.td > 0).astype(int)
GM = G[["game_id", "season", "week", "home_team", "away_team", "spread_line", "total_line", "wind", "temp", "roof"]].copy(); GM["t"] = GM.season * 100 + GM.week
PG = PG.merge(GM, on="game_id", how="inner"); PG["is_home"] = (PG.posteam == PG.home_team).astype(float)
PG["spread"] = np.where(PG.is_home == 1, PG.spread_line, -PG.spread_line); PG["total"] = PG.total_line; PG["imp_pts"] = PG.total / 2 + PG.spread / 2; PG["opp_imp"] = PG.total / 2 - PG.spread / 2
PG["dome"] = PG.roof.isin(["dome", "closed"]).astype(float); PG["windx"] = np.where(PG.dome == 1, 0.0, PG.wind.fillna(6.0)); PG["tempx"] = np.where(PG.dome == 1, 70.0, PG.temp.fillna(55.0))
PG = PG.sort_values(["pid", "t"]).reset_index(drop=True); g = PG.groupby("pid")
def ew(col, hl, nmx): PG[nmx] = g[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=1).mean())
for col, hl, nmx in [("car", 5, "car_e"), ("tgt", 5, "tgt_e"), ("rz_car", 6, "rzc_e"), ("rz_tgt", 6, "rzt_e"), ("gl_car", 8, "glc_e"), ("gl_tgt", 8, "glt_e"), ("rz_share", 6, "rzs_e"), ("gl_share", 8, "gls_e"), ("td", 6, "td6"), ("td", 20, "td20")]: ew(col, hl, nmx)
PG["n_prior"] = g.cumcount(); PG["elig"] = ((PG.car_e + PG.tgt_e) >= 1.5) & (PG.n_prior >= 3)
BASE = ["imp_pts", "opp_imp", "spread", "total", "car_e", "tgt_e", "td6", "td20", "n_prior", "is_home", "week"]; RZ = ["rzc_e", "rzt_e", "glc_e", "glt_e", "rzs_e", "gls_e"]; WX = ["windx", "tempx", "dome"]
A = PG[PG.elig]; te = A[(A.season >= 2025) & (A.week <= 18)]; print("test rows", len(te), "rate", round(te.any_td.mean(), 3), flush=True)
ll = lambda y, p: -(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - np.clip(p, 1e-4, 1 - 1e-4)))
def boot(a, b, d, n=800):
    t = pd.DataFrame({"g": d.game_id.values, "x": a - b}).groupby("g").x.agg(["sum", "count"]); s, c = t["sum"].values, t["count"].values; o = []
    for _ in range(n): i = rng.integers(0, len(s), len(s)); o.append(s[i].sum() / c[i].sum())
    return [round(float(np.mean(a - b)), 4), round(float(np.percentile(o, 2.5)), 4), round(float(np.percentile(o, 97.5)), 4)]
def fit(feats, start=2006):
    d = A[(A.season >= start) & (A.season <= 2024)]; m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=5.0, random_state=0).fit(d[feats], d.any_td); return m
def pr(m, feats): return m.predict_proba(te[feats])[:, 1]
m0 = fit(BASE); p0 = pr(m0, BASE); L0 = ll(te.any_td.values, p0); R["td_base_logloss"] = round(float(L0.mean()), 4)
m1 = fit(BASE + RZ); p1 = pr(m1, BASE + RZ); L1 = ll(te.any_td.values, p1); R["td_rz_logloss"] = round(float(L1.mean()), 4); R["1_red_zone_adds"] = boot(L1, L0, te)   # negative = RZ features help
m2 = fit(BASE + RZ + WX); p2 = pr(m2, BASE + RZ + WX); L2 = ll(te.any_td.values, p2); R["3_weather_adds_to_rz"] = boot(L2, L1, te)
for nmx, drop in [("td_history", ["td6", "td20"]), ("rz_share_only", ["rzc_e", "rzt_e", "glc_e", "glt_e"])]:
    f = [x for x in BASE + RZ if x not in drop]; R[f"drop_{nmx}"] = boot(ll(te.any_td.values, pr(fit(f), f)), L1, te)
for st in (1999, 2006, 2012, 2016):
    f = BASE + RZ; Ls = ll(te.any_td.values, pr(fit(f, st), f)); R[f"train_from_{st}"] = dict(logloss=round(float(Ls.mean()), 4), vs_2006=boot(Ls, L1, te))
print({k: v for k, v in R.items()}, flush=True)
# ---------- 4 team scoring environment
T = TG.merge(GM, on="game_id"); T["is_home"] = (T.posteam == T.home_team).astype(float); T["spread"] = np.where(T.is_home == 1, T.spread_line, -T.spread_line); T["total"] = T.total_line
T["imp_pts"] = T.total / 2 + T.spread / 2; T["opp_imp"] = T.total / 2 - T.spread / 2; T["dome"] = T.roof.isin(["dome", "closed"]).astype(float); T["windx"] = np.where(T.dome == 1, 0.0, T.wind.fillna(6.0)); T["tempx"] = np.where(T.dome == 1, 70.0, T.temp.fillna(55.0))
T["otd"] = T.t_ptd + T.t_rtd; T["rzpass"] = T.t_rz_pass / T.t_rz_plays.clip(lower=1); T["passrate"] = T.t_pass / T.t_plays.clip(lower=1); T["glpass"] = T.t_gl_pass / T.t_gl_plays.clip(lower=1)
ph = pd.DataFrame([dict(game_id="tonight", posteam=a, season=2026, week=16, t=202616, is_home=float(a == home), spread=(favm if a == away else -favm), total=tot, windx=6.0, tempx=40.0, dome=0.0) for a in (away, home)])
ph["imp_pts"] = ph.total / 2 + ph.spread / 2; ph["opp_imp"] = ph.total / 2 - ph.spread / 2; ph["tonight"] = 1; T["tonight"] = 0
for c in ["t_ptd", "t_rtd", "otd", "rzpass", "passrate", "glpass"]: ph[c] = 0.0
T = pd.concat([T, ph], ignore_index=True).sort_values(["posteam", "t"]).reset_index(drop=True); tg = T.groupby("posteam")
for col, hl, nmx in [("t_ptd", 8, "ptd_e"), ("t_rtd", 8, "rtd_e"), ("rzpass", 10, "rzp_e"), ("passrate", 10, "pr_e"), ("glpass", 12, "glp_e"), ("otd", 8, "otd_e")]: T[nmx] = tg[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=3).mean())
T["opp"] = np.where(T.posteam == T.home_team, T.away_team, T.home_team)
Tt = T[(T.tonight == 0) & (T.season >= 2002) & T.imp_pts.notna() & T.ptd_e.notna()]; ttr = Tt[Tt.season <= 2024]; tte = Tt[(Tt.season >= 2025) & (Tt.week <= 18)]
PF = lambda f, y, d=ttr: HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=200, l2_regularization=5.0, random_state=0).fit(d[f], d[y])
dev = lambda y, m: 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m))
SC = ["imp_pts", "opp_imp", "total", "spread"]; HS = ["ptd_e", "rtd_e", "otd_e"]; RP = ["rzp_e", "pr_e", "glp_e"]
for y in ("t_ptd", "otd"):
    mb = PF(SC, y); lb = np.clip(mb.predict(tte[SC]), 0.05, 6); Db = dev(tte[y].values, lb)
    R[f"4_{y}_deviance_base"] = round(float(Db.mean()), 4)
    for nmx, add in [("history", HS), ("rz_pass_rate", RP), ("weather", WX[:2] + ["dome"]), ("all", HS + RP + ["windx", "tempx", "dome"])]:
        f = SC + add; l = np.clip(PF(f, y).predict(tte[f]), 0.05, 6); R[f"4_{y}_adds_{nmx}"] = boot(dev(tte[y].values, l), Db, tte)   # negative = helps
    tte = tte.assign(**{f"lam_{y}": lb})
    R[f"4_{y}_dispersion"] = dict(mean_pred=round(float(lb.mean()), 3), mean_act=round(float(tte[y].mean()), 3), var_over_mean_resid=round(float(((tte[y] - lb) ** 2).mean() / lb.mean()), 3))
    R[f"4_{y}_tail"] = {k: [round(float(poisson.sf(k - 1, lb).mean()), 3), round(float((tte[y] >= k).mean()), 3)] for k in (1, 2, 3, 4)}
print({k: v for k, v in R.items() if k.startswith("4_")}, flush=True)
# tonight team environment: best tested spec (fit on all through 2026 wk15)
tt = T[T.tonight == 1].copy(); allr = Tt; spec = SC
lam = {}
for y in ("t_ptd", "t_rtd"):
    mm = PF(spec, y, allr); lam[y] = {r.posteam: float(np.clip(mm.predict(pd.DataFrame([r[spec]]).astype(float))[0], 0.05, 6)) for _, r in tt.iterrows()}
R["tonight_team_lambda"] = lam
lo = {a: lam["t_ptd"][a] + lam["t_rtd"][a] for a in (away, home)}; R["tonight_team_total_td"] = lo
k = np.arange(0, 10); pa = poisson.pmf(k, lo[away]); ph_ = poisson.pmf(k, lo[home])
R["tonight_both_score_ge1"] = round(float((1 - pa[0]) * (1 - ph_[0])), 3); R["tonight_both_ge2"] = round(float((1 - pa[:2].sum()) * (1 - ph_[:2].sum())), 3); R["tonight_away_ge3"] = round(float(1 - pa[:3].sum()), 3)
print({k: v for k, v in R.items() if k.startswith("tonight")}, flush=True)
# ---------- 5 classic angles on totals / spreads
G2 = G[G.season >= 1999].dropna(subset=["total_line", "spread_line", "result"]).copy(); G2["tr"] = (G2.home_score + G2.away_score) - G2.total_line; G2["sr"] = G2.result - G2.spread_line
G2 = G2.sort_values(["season", "week"]); rows = []
H = G2.melt(id_vars=["game_id", "season", "week"], value_vars=["home_team", "away_team"], value_name="team").merge(G2[["game_id", "home_team", "result"]], on="game_id"); H["m"] = np.where(H.variable == "home_team", H.result, -H.result)
H = H.sort_values(["team", "season", "week"]); H["prev_m"] = H.groupby("team").m.shift(1); G2 = G2.merge(H[H.variable == "home_team"][["game_id", "prev_m"]].rename(columns={"prev_m": "h_prev"}), on="game_id").merge(H[H.variable == "away_team"][["game_id", "prev_m"]].rename(columns={"prev_m": "a_prev"}), on="game_id")
def angle(name, mask, kind, side):   # kind 'tr' totals or 'sr' spread ; side 'under'/'over'/'home'/'away'
    d = G2[mask & (G2[kind] != 0)]; w = (d[kind] < 0) if side == "under" else (d[kind] > 0) if side in ("over", "home") else (d[kind] < 0)
    out = {}
    for lab, dd in (("1999-2012", d[d.season <= 2012]), ("2013-2026", d[d.season >= 2013])):
        ww = w[dd.index]; n = len(dd); k_ = int(ww.sum()); out[lab] = dict(n=n, win=round(k_ / max(n, 1), 3), p_vs_524=round(float(binomtest(k_, n, 0.524, alternative="greater").pvalue), 3) if n else None)
    R["5_angle_" + name] = out
angle("under_wind15_outdoor", (G2.wind >= 15) & (~G2.roof.isin(["dome", "closed"])), "tr", "under")
angle("under_wind10_outdoor", (G2.wind >= 10) & (~G2.roof.isin(["dome", "closed"])), "tr", "under")
angle("home_after_20pt_loss", G2.h_prev <= -20, "sr", "home"); angle("away_after_20pt_loss", G2.a_prev <= -20, "sr", "away")
angle("under_night_game", G2.gametime.astype(str) >= "19:", "tr", "under"); angle("under_cold_lt32_outdoor", (G2.temp <= 32) & (~G2.roof.isin(["dome", "closed"])), "tr", "under")
angle("home_dog_div", (G2.div_game == 1) & (G2.spread_line < 0), "sr", "home"); angle("home_off_bye", G2.home_rest >= 13, "sr", "home"); angle("over_dome", G2.roof.isin(["dome", "closed"]), "tr", "over")
R["5_tries"] = 9; R["5_note"] = "need p<~0.006 (0.05/9) in BOTH halves to survive multiple testing"; print({k: v for k, v in R.items() if k.startswith("5_")}, flush=True)
# ---------- 6 new-starter QBs: attempts and completions
S = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob("/tmp/props/stats_player_week_*.csv"))], ignore_index=True); S = S[(S.season_type == "REG") & (S.position == "QB") & (S.attempts >= 15)].merge(G[["game_id", "spread_line", "total_line", "home_team"]], on="game_id")
S["t"] = S.season * 100 + S.week; S = S.sort_values(["player_id", "t"]); S["spread"] = np.where(S.team == S.home_team, S.spread_line, -S.spread_line); S["imp"] = S.total_line / 2 + S.spread / 2
first = S.groupby("player_id").season.transform("min"); S = S[first >= 2018].copy(); S["s"] = S.groupby("player_id").cumcount()
for col in ("attempts", "completions"):
    S[col + "_own"] = S.groupby("player_id")[col].transform(lambda x: x.shift(1).expanding().mean())
    tr_ = S[(S.season <= 2022)]; from numpy.linalg import lstsq
    Xm = np.c_[np.ones(len(tr_)), tr_.imp, tr_.spread, tr_.total_line]; b = lstsq(Xm, tr_[col].values, rcond=None)[0]; S[col + "_base"] = np.c_[np.ones(len(S)), S.imp, S.spread, S.total_line] @ b
    ev = S[(S.season >= 2023) & (S.s.between(1, 8))]; out = {}
    for k_ in (0, 1, 2, 3, 5, 8, 12, 1000):
        pred = (ev[col + "_own"] * ev.s + ev[col + "_base"] * k_) / (ev.s + k_); out[str(k_)] = round(float(np.sqrt(((ev[col] - pred) ** 2).mean())), 3)
    R[f"6_{col}_rmse_by_prior_weight_k"] = dict(n=len(ev), **out)
    R[f"6_{col}_resid_sd_base"] = round(float((ev[col] - ev[col + "_base"]).std()), 2)
print({k: v for k, v in R.items() if k.startswith("6_")}, flush=True)
json.dump(R, open("data/nfl_deep_results.json", "w"), indent=1, default=str)
