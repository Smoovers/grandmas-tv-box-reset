"""NFL props for one game: (A) which matchup features matter, out of time; (B) score every Kalshi prop on the game, both sides of every alt line, into a be-right list and an edge list.
Usage: python3 -I wp/nfl_tonight.py HOU PHI 7.5 36.0     (away home fav_margin_for_away total)   needs /tmp/props (wp/props_fetch.sh) and data/nfl_hou_phi.json
A: fit <=2024 wk22, test 2025-26 (week<=15): Poisson deviance of the mean, per feature group removed, game-clustered bootstrap CI.
B: mean model fit <=2024, distribution table from 2025-26 predictions, line probabilities from it. Kalshi 'X+' = at least X = over X-0.5."""
import sys, re, json, unicodedata, numpy as np, pandas as pd
sys.path.insert(0, "wp"); import props_nfl as P0
from sklearn.ensemble import HistGradientBoostingRegressor
away, home, favm, tot = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])   # favm: margin the AWAY team is favoured by
P0.STATS["receptions"] = (("WR", "TE", "RB"), "targets", 2.0); P0.STATS["carries"] = (("RB", "QB"), "carries", 6.0); P0.STATS["attempts"] = (("QB",), "attempts", 20.0)
MAP = {"KXNFLPASSYDS": "passing_yards", "KXNFLRECYDS": "receiving_yards", "KXNFLRSHYDS": "rushing_yards", "KXNFLREC": "receptions", "KXNFLRSHATT": "carries", "KXNFLPASSATT": "attempts"}
nm = lambda s: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()).replace(" jr", "").replace(" iii", "").replace(" ii", "").strip()
K = json.load(open("data/nfl_hou_phi.json")); X = P0.load()
inj = pd.read_csv("/tmp/props/injuries_2026.csv", low_memory=False); inj = inj[inj.week == inj.week.max()]; inj["k"] = inj.full_name.map(nm); STAT_ST = dict(zip(inj.k, inj.report_status))
# ---- candidates: players named in the Kalshi markets -> placeholder row for tonight
want = {}
for ser, stat in MAP.items():
    for r in K.get(ser, []):
        m = re.match(r"(.+?): (\d+)\+", r["yes_sub_title"] or "")
        if m: want.setdefault(stat, {}).setdefault(nm(m.group(1)), []).append((int(m.group(2)), r))
last = X.sort_values("t").groupby("player_id").tail(1); last = last[(last.season == 2026) & last.team.isin([away, home])]
ph = last.copy(); ph["week"] = 16; ph["t"] = 202616; ph["game_id"] = f"2026_16_{away}_{home}"; ph["opponent_team"] = np.where(ph.team == away, home, away); ph["home_team"] = home; ph["away_team"] = away
sp_home = -favm; ph["spread_line"] = sp_home; ph["total_line"] = tot; ph["is_home"] = (ph.team == home).astype(float); ph["spread"] = np.where(ph.is_home == 1, sp_home, -sp_home)
ph["imp_pts"] = tot / 2 + ph.spread / 2; ph["opp_imp"] = tot / 2 - ph.spread / 2
num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and c not in ("season", "week", "t", "is_home", "spread", "imp_pts", "opp_imp", "spread_line", "total_line")]
for c in num: ph[c] = 0.0
XA = pd.concat([X, ph], ignore_index=True)
def dev(y, mu): mu = np.maximum(mu, 1e-3); return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0) - (y - mu))
GROUPS = {"no def_rel (opp vs position)": ["def_rel"], "no game script (spread/total/implied pts)": ["imp_pts", "opp_imp", "spread"], "no home/away": ["is_home"], "no usage (targets/carries/att)": ["u", "ypu"]}
def fit(P, stat, feats, tmax):
    T = P[(P.t <= tmax) & (P.n_prior >= 3)]
    return HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=80, l2_regularization=1.0, random_state=0).fit(T[feats], T[stat].clip(lower=0))
res = {}; ALL = {}
print("=== A. what matters (test 2025-26, fit <=2024) ===")
for stat in ("passing_yards", "receiving_yards", "rushing_yards", "receptions", "carries", "attempts"):
    pos, use, thr = P0.STATS[stat]; P = P0.build(XA, stat); T = P[(P.t > 202422) & (P.t <= 202615) & (P.n_prior >= 4) & (P.m >= thr)].copy()
    full = fit(P, stat, P0.FEATS, 202422); T["mu"] = full.predict(T[P0.FEATS]); d_full = dev(T[stat].values, T.mu.values); base = dev(T[stat].values, T.m.values)
    gid = T.game_id.values; ug = pd.unique(gid); idx = {g: np.where(gid == g)[0] for g in ug}; rng = np.random.default_rng(0)
    def ci(diff):
        per = np.array([diff[idx[g]].sum() for g in ug]); n = np.array([len(idx[g]) for g in ug]); bs = []
        for _ in range(300):
            s = rng.integers(0, len(ug), len(ug)); bs.append(per[s].sum() / n[s].sum())
        return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    out = {"n": len(T), "full dev": float(d_full.mean()), "vs plain avg (plain-minus-model, + = model better)": ci(base - d_full)}
    for lab, drop in GROUPS.items():
        f2 = [f for f in P0.FEATS if f not in drop]; m2 = fit(P, stat, f2, 202422); out[lab] = ci(dev(T[stat].values, m2.predict(T[f2])) - d_full)
    res[stat] = out; print(f"\n{stat} n={len(T)} full deviance {d_full.mean():.3f}")
    for k, v in out.items():
        if isinstance(v, tuple): print(f"  {k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" + ("   <-- matters" if v[1] > 0 else ""))
    # ---- B: distribution and tonight's rows
    m_full = full; cal = P[(P.t > 202422) & (P.t <= 202615) & (P.n_prior >= 4) & (P.m >= thr)]
    tab_m = P0.dist_table(m_full.predict(cal[P0.FEATS]), cal[stat].values); tab_b = P0.dist_table(cal.m.values, cal[stat].values)
    tn = P[(P.t == 202616) & (P.n_prior >= 3)].copy(); tn["mu"] = m_full.predict(tn[P0.FEATS]); tn["k"] = tn.player_display_name.map(nm); ALL[stat] = (tn, tab_m, tab_b)
# ---- B. score markets
fee = lambda p: np.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100; rows = []
hist = X[(X.season == 2026) & (X.week <= 15)]
for stat, d in want.items():
    tn, tab_m, tab_b = ALL[stat]
    for k, lst in d.items():
        r0 = tn[tn.k == k]
        if not len(r0): continue
        r0 = r0.iloc[0]; st = STAT_ST.get(k); pid = r0.player_id
        hh = hist[(hist.team == r0.team)]; wks = sorted(hh.week.unique())[-6:]; gp = hist[(hist.player_id == pid) & (hist.week.isin(wks))]
        played = int((gp[P0.STATS[stat][1]] > 0).sum()); use_now = float(gp.sort_values("week").tail(3)[P0.STATS[stat][1]].mean()) if len(gp) else 0.0
        for X_, r in lst:
            ya, yb = r.get("yes_ask_dollars"), r.get("yes_bid_dollars")
            if ya is None or yb is None: continue
            ya, yb = float(ya), float(yb); line = X_ - 0.5; pm = P0.p_over(r0.mu, line, tab_m); pb = P0.p_over(r0.m, line, tab_b); km = (ya + yb) / 2
            rows.append(dict(player=r0.player_display_name, team=r0.team, pos=r0.position, stat=stat, line=f"{X_}+", mu=round(float(r0.mu), 1), plain=round(float(r0.m), 1), usage3=round(use_now, 1), played6=played, status=st, ticker=r["ticker"], yes_bid=yb, yes_ask=ya, p_model=pm, p_plain=pb, kmid=km))
R = pd.DataFrame(rows); R.to_json("data/nfl_props_scored_HOUPHI.json", orient="records"); json.dump({k: {a: b for a, b in v.items()} for k, v in res.items()}, open("data/nfl_props_matters.json", "w"), indent=1, default=str)
print("\nscored", len(R), "markets for", R.player.nunique(), "players")
