"""NFL touchdown model (paper research, read-only). Two parts, both tested OUT OF TIME (fit <=2024, test 2025-26) with a game-clustered bootstrap.
 A) anytime TD (rushing+receiving) for RB/WR/TE/QB: classifier vs baselines (position rate, EWM TD rate) + ablations (script / usage / TD history).
 B) QB passing TDs: Poisson mean vs EWM baseline, calibration of P(1+), P(2+), P(3+).
Then scores Kalshi KXNFLTD 1+ and KXNFLPASSTDS ladders for one game and compares to the ask.
Usage: python3 -I wp/nfl_td.py HOU PHI 7.5 36.0      (away home fav_margin_for_away total)   needs /tmp/props and data/nfl_xmas.json
Writes data/nfl_td_results_x.json and data/nfl_td_scored_<away><home>.json"""
import sys, re, json, unicodedata, numpy as np, pandas as pd
sys.path.insert(0, "wp"); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from scipy.stats import poisson
away, home, favm, tot = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
nm = lambda s: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()).replace(" jr", "").replace(" iii", "").replace(" ii", "").strip()
rng = np.random.default_rng(0)
X = P0.load(); X = X[X.position.isin(["QB", "RB", "WR", "TE"])].copy()
# ---- placeholder rows for tonight (so features are computed from every prior game, shift(1) keeps them leak-free)
last = X.sort_values("t").groupby("player_id").tail(1); last = last[(last.season == 2026) & last.team.isin([away, home])]
ph = last.copy(); ph["week"] = 16; ph["t"] = 202616; ph["game_id"] = f"2026_16_{away}_{home}"; ph["opponent_team"] = np.where(ph.team == away, home, away)
sp_home = -favm; ph["is_home"] = (ph.team == home).astype(float); ph["spread"] = np.where(ph.is_home == 1, sp_home, -sp_home)
ph["total_line"] = tot; ph["imp_pts"] = tot / 2 + ph.spread / 2; ph["opp_imp"] = tot / 2 - ph.spread / 2; ph["tonight"] = 1
for c in ["rushing_tds", "receiving_tds", "passing_tds", "carries", "targets", "attempts", "rushing_yards", "receiving_yards", "passing_yards", "target_share", "air_yards_share", "receiving_air_yards"]: ph[c] = 0.0
X["tonight"] = 0; X = pd.concat([X, ph], ignore_index=True).sort_values(["player_id", "t"]).reset_index(drop=True)
X["td"] = (X.rushing_tds.fillna(0) + X.receiving_tds.fillna(0)); X["any_td"] = (X.td > 0).astype(int); X["rush_td"] = X.rushing_tds.fillna(0); X["rec_td"] = X.receiving_tds.fillna(0)
g = X.groupby("player_id")
def ew(col, hl, name):
    X[name] = g[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=1).mean())
for col, hl, nmx in [("td", 6, "td6"), ("td", 20, "td20"), ("rush_td", 8, "rtd"), ("rec_td", 8, "ctd"), ("carries", 5, "car"), ("targets", 5, "tgt"), ("target_share", 5, "tsh"), ("air_yards_share", 5, "ash"), ("receiving_air_yards", 5, "air"), ("rushing_yards", 5, "ryd"), ("receiving_yards", 5, "cyd"), ("attempts", 5, "att"), ("passing_tds", 6, "ptd"), ("passing_tds", 20, "ptd20"), ("passing_yards", 5, "pyd")]:
    ew(col, hl, nmx)
X["n_prior"] = g.cumcount(); X["pos_n"] = X.position.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
# team context of usage: player's share of team carries (EWM)
X["tcar"] = X.groupby(["team", "game_id"]).carries.transform("sum"); X["csh_g"] = X.carries / X.tcar.clip(lower=1); X["csh_g"] = X.csh_g.where(X.tonight == 0, 0.0)
X["csh"] = X.groupby("player_id").csh_g.transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())
X["total"] = X.total_line
SCRIPT = ["imp_pts", "opp_imp", "spread", "total"]; USAGE = ["car", "tgt", "tsh", "ash", "air", "csh", "ryd", "cyd"]; HIST = ["td6", "td20", "rtd", "ctd"]; CTX = ["n_prior", "pos_n", "is_home", "week"]
X["elig"] = ((X.car.fillna(0) + X.tgt.fillna(0)) >= 1.5) & (X.n_prior >= 3) & (X.position != "QB")
Q = X[(X.position == "QB") & (X.att.fillna(0) >= 12) & (X.n_prior >= 3)].copy()
A = X[X.elig].copy(); tr = A[(A.season <= 2024) & (A.tonight == 0)]; te = A[(A.season >= 2025) & (A.week <= 18) & (A.tonight == 0)]
print("anytime-TD rows train", len(tr), "test", len(te), "test base rate", round(te.any_td.mean(), 3), flush=True)
ll = lambda y, p: -(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - np.clip(p, 1e-4, 1 - 1e-4)))
def fitc(feats, d=tr):
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=5.0, random_state=0); m.fit(d[feats], d.any_td); return m
def boot(a, b, d, n=1000):   # mean(a-b) per game-clustered bootstrap; positive = a has more loss
    t = pd.DataFrame({"g": d.game_id.values, "x": a - b}).groupby("g").x.agg(["sum", "count"]); s, c = t["sum"].values, t["count"].values; out = []
    for _ in range(n): i = rng.integers(0, len(s), len(s)); out.append(s[i].sum() / c[i].sum())
    return float(np.mean(a - b)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
res = {}
pos_rate = tr.groupby("position").any_td.mean(); p_pos = te.position.map(pos_rate).values
w = te.n_prior / (te.n_prior + 6.0); p_ewm = 1 - np.exp(-(w * te.td6.fillna(0) + (1 - w) * te.position.map(tr.groupby("position").td.mean())))
base_ll = ll(te.any_td.values, p_ewm.values)
res["anytime_base_rate_logloss"] = float(ll(te.any_td.values, te.any_td.mean()).mean()); res["pos_rate_logloss"] = float(ll(te.any_td.values, p_pos).mean()); res["ewm_rate_logloss"] = float(base_ll.mean())
full = SCRIPT + USAGE + HIST + CTX; mf = fitc(full); pf = mf.predict_proba(te[full])[:, 1]; res["model_full_logloss"] = float(ll(te.any_td.values, pf).mean())
res["model_vs_ewm"] = boot(ll(te.any_td.values, pf), base_ll, te)
for nmx, drop in [("script", SCRIPT), ("usage", USAGE), ("td_history", HIST)]:
    f = [x for x in full if x not in drop]; p = fitc(f).predict_proba(te[f])[:, 1]
    res[f"drop_{nmx}"] = boot(ll(te.any_td.values, p), ll(te.any_td.values, pf), te)   # positive = removing it hurt (it matters)
    print("ablation", nmx, [round(v, 4) for v in res[f"drop_{nmx}"]], flush=True)
lr_feats = ["imp_pts", "car", "tgt", "csh", "tsh", "td6", "td20", "pos_n"]; Z = tr[lr_feats].fillna(0); mu_, sd_ = Z.mean(), Z.std() + 1e-9
lr = LogisticRegression(C=1.0, max_iter=500).fit((Z - mu_) / sd_, tr.any_td); plr = lr.predict_proba((te[lr_feats].fillna(0) - mu_) / sd_)[:, 1]; res["logit_vs_ewm"] = boot(ll(te.any_td.values, plr), base_ll, te); res["logit_logloss"] = float(ll(te.any_td.values, plr).mean())
res["model_vs_logit"] = boot(ll(te.any_td.values, pf), ll(te.any_td.values, plr), te)
te = te.assign(pf=pf, pl=plr, pe=p_ewm.values)
cal = te.assign(b=pd.qcut(te.pf, 8, duplicates="drop")).groupby("b", observed=True).agg(pred=("pf", "mean"), actual=("any_td", "mean"), n=("any_td", "size")); res["calibration_anytime"] = cal.round(3).reset_index(drop=True).to_dict("records")
print("anytime", {k: v for k, v in res.items() if k != "calibration_anytime"}, flush=True); print(cal.round(3), flush=True)
# ---- B: QB passing TDs
qf = ["ptd", "ptd20", "att", "pyd"] + SCRIPT + ["n_prior", "is_home", "week"]; qtr = Q[(Q.season <= 2024) & (Q.tonight == 0)]; qte = Q[(Q.season >= 2025) & (Q.week <= 18) & (Q.tonight == 0)]
mq = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=150, l2_regularization=5.0, random_state=0).fit(qtr[qf], qtr.passing_tds)
lam = np.clip(mq.predict(qte[qf]), 0.05, 5); lam_b = np.clip(qte.ptd.fillna(qtr.passing_tds.mean()).values, 0.05, 5)
dev = lambda y, m: 2 * (np.where(y > 0, y * np.log(y / m), 0) - (y - m))
res["qb_n"] = len(qte); res["qb_dev_model_vs_ewm"] = boot(dev(qte.passing_tds.values, lam), dev(qte.passing_tds.values, lam_b), qte)
qf2 = [x for x in qf if x not in SCRIPT]; m2 = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=150, l2_regularization=5.0, random_state=0).fit(qtr[qf2], qtr.passing_tds)
res["qb_drop_script"] = boot(dev(qte.passing_tds.values, np.clip(m2.predict(qte[qf2]), 0.05, 5)), dev(qte.passing_tds.values, lam), qte)
qcal = []
for k in (1, 2, 3): qcal.append(dict(k=k, pred=float(poisson.sf(k - 1, lam).mean()), actual=float((qte.passing_tds >= k).mean())))
res["qb_calibration"] = qcal; print("QB", res["qb_dev_model_vs_ewm"], res["qb_drop_script"], qcal, flush=True)
# dispersion check: is Poisson tail right? actual vs predicted by lam tercile
qte = qte.assign(lam=lam); res["qb_tail_by_lam"] = qte.assign(b=pd.qcut(qte.lam, 3)).groupby("b", observed=True).apply(lambda d: dict(lam=float(d.lam.mean()), p1=float((d.passing_tds >= 1).mean()), p2=float((d.passing_tds >= 2).mean()), p3=float((d.passing_tds >= 3).mean()), pp1=float(poisson.sf(0, d.lam).mean()), pp2=float(poisson.sf(1, d.lam).mean()), pp3=float(poisson.sf(2, d.lam).mean()))).tolist()
print(res["qb_tail_by_lam"], flush=True)
# ---- tonight: refit on everything through 2026 wk15 (no leakage for tonight) and score Kalshi
fa = A[A.tonight == 0]; mt = fitc(full, fa); fq = Q[Q.tonight == 0]
mqt = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=150, l2_regularization=5.0, random_state=0).fit(fq[qf], fq.passing_tds)
T = X[X.tonight == 1].copy(); inj = pd.read_csv("/tmp/props/injuries_2026.csv", low_memory=False); inj = inj[inj.week == inj.week.max()]; inj["k"] = inj.full_name.map(nm); ST = dict(zip(inj.k, inj.report_status))
K = json.load(open("data/nfl_xmas.json")); fee = lambda p: np.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100; rows = []
T["k"] = T.player_display_name.map(nm)
for ser, kind in (("KXNFLTD", "anytime"), ("KXNFLPASSTDS", "pass")):
    for r in [q for q in K.get(ser, []) if sys.argv[5] in q["event_ticker"]]:
        m = re.match(r"(.+?): (\d+)\+", r["yes_sub_title"] or "")
        if not m: continue
        n_, k_ = nm(m.group(1)), int(m.group(2)); t = T[T.k == n_]
        if t.empty: continue
        t = t.iloc[0]; yb, ya = float(r["yes_bid_dollars"]), float(r["yes_ask_dollars"])
        if kind == "anytime":
            if k_ != 1 or t.position == "QB" and False: continue
            p = float(mt.predict_proba(pd.DataFrame([t[full]]).astype(float))[:, 1][0]); recent = int(X[(X.player_id == t.player_id) & (X.tonight == 0) & (X.season == 2026)].tail(8).any_td.sum()); gms = int(min(8, len(X[(X.player_id == t.player_id) & (X.tonight == 0) & (X.season == 2026)])))
            rows.append(dict(player=t.player_display_name, team=t.team, pos=t.position, bet="1+ TD", p_model=p, p_ewm=float(1 - np.exp(-(t.td6 if t.td6 == t.td6 else 0))), usage=f"car {t.car:.1f} tgt {t.tgt:.1f}", last8=f"{recent}/{gms}", status=ST.get(n_), yes_bid=yb, yes_ask=ya, ticker=r["ticker"]))
        else:
            if t.position != "QB": continue
            l = float(np.clip(mqt.predict(pd.DataFrame([t[qf]]).astype(float))[0], 0.05, 5)); p = float(poisson.sf(k_ - 1, l))
            rows.append(dict(player=t.player_display_name, team=t.team, pos="QB", bet=f"{k_}+ pass TD", p_model=p, lam=l, status=ST.get(n_), yes_bid=yb, yes_ask=ya, ticker=r["ticker"]))
R = pd.DataFrame(rows)
R["edge_yes"] = (R.p_model - R.yes_ask - R.yes_ask.map(fee)).round(3); R["edge_no"] = ((1 - R.p_model) - (1 - R.yes_bid) - (1 - R.yes_bid).map(lambda a: fee(a))).round(3)
R = R.sort_values("edge_yes", ascending=False); R.to_json(f"data/nfl_td_scored_{away}{home}.json", orient="records"); json.dump(res, open("data/nfl_td_results_x.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250); print(R[[c for c in R.columns if c != "ticker"]].round(3).to_string(), flush=True)
