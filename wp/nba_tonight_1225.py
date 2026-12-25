"""Tonight's NBA slate vs Kalshi (read-only prices from data/nba_slate.json). Player props: GBM(+teammates-out minutes) + NB dispersion by mean tier (props_nba_v1/v2 recipe, graded out of time vs a last-10 average, NOT vs a market).
Game lines: our own margin Elo + the 9-book de-vigged consensus (state.json odds_cache). Paper research only.  usage: python3 -I wp/nba_tonight.py /tmp/nbap"""
import sys, json, re, math, unicodedata, numpy as np, pandas as pd
from scipy.stats import nbinom, norm
from sklearn.ensemble import HistGradientBoostingRegressor as H
D = sys.argv[1]; TODAY = "2026-12-25"
fee = lambda p: math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100
def nm(s): s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower(); s = re.sub(r"[^a-z ]", "", s); return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))
K = json.load(open("data/nba_slate.json")); dol = lambda m, k: (float(m[k + "_dollars"]) if m.get(k + "_dollars") not in (None, "") else None)
d = pd.concat([pd.read_parquet(f"{D}/pb{y}.parquet") for y in range(2022, 2028)]); d = d[d.season_type == 2].copy(); d["min"] = pd.to_numeric(d.minutes, errors="coerce")
d = d[(d.did_not_play == False) & (d["min"] > 0)].copy(); d["game_date"] = pd.to_datetime(d.game_date)
NICK = dict(ATL="Hawks", BOS="Celtics", BKN="Nets", CHA="Hornets", CHI="Bulls", CLE="Cavaliers", DAL="Mavericks", DEN="Nuggets", DET="Pistons", GSW="Warriors", HOU="Rockets", IND="Pacers", LAC="Clippers", LAL="Lakers", MEM="Grizzlies", MIA="Heat", MIL="Bucks", MIN="Timberwolves", NOP="Pelicans", NYK="Knicks", OKC="Thunder", ORL="Magic", PHI="76ers", PHX="Suns", POR="Trail Blazers", SAC="Kings", SAS="Spurs", TOR="Raptors", UTA="Jazz", WAS="Wizards")
cur = d[d.season == 2027].drop_duplicates("team_id", keep="last")
code2tid = {}
for c, n in NICK.items():
    r = cur[cur.team_name.str.contains(n, case=False, regex=False)]
    if len(r): code2tid[c] = int(r.team_id.iloc[0])
print("teams mapped", len(code2tid))
# ---------- tonight's roster proxy = players with Kalshi prop markets ----------
players = {}   # (athlete_id) -> dict(team code, opp code, home)
last = d.sort_values(["game_date", "game_id"]).drop_duplicates("athlete_id", keep="last").set_index("athlete_id"); byname = {}
for aid, r in last.iterrows(): byname.setdefault(nm(r.athlete_display_name), []).append((r.game_date, aid))
unmatched = set()
for ser in ("KXNBAPTS", "KXNBAREB", "KXNBAAST", "KXNBA3PT"):
    for m in K[ser]:
        if "26DEC25" not in m["ticker"]: continue
        ev = m["event_ticker"].split("-")[1][7:]; away, home = ev[:3], ev[3:]; pre = m["ticker"].split("-")[2][:3]; name = nm(m["title"].split(":")[0])
        c = byname.get(name)
        if not c: unmatched.add(m["title"].split(":")[0]); continue
        aid = max(c)[1]
        players[aid] = dict(code=pre, opp=(home if pre == away else away), home=int(pre == home), name=m["title"].split(":")[0])
print("players with markets", len(players), "| unmatched names", sorted(unmatched)[:15])
# ---------- pseudo rows for tonight ----------
rows = []
for i, (aid, p) in enumerate(players.items()):
    r = last.loc[aid].copy(); r["athlete_id"] = aid; r["game_id"] = 9_000_000_000 + i; r["game_date"] = pd.Timestamp(TODAY); r["season"] = 2027; r["season_type"] = 2
    r["team_id"] = code2tid.get(p["code"], r["team_id"]); r["opponent_team_id"] = code2tid.get(p["opp"]); r["home_away"] = "home" if p["home"] else "away"
    for c in ("points", "rebounds", "assists", "three_point_field_goals_made", "opponent_team_score"): r[c] = np.nan
    r["min"] = 1.0; r["did_not_play"] = False; r["starter"] = False; rows.append(r)
P = pd.DataFrame(rows); P["game_id"] = P.game_id.astype("int64")
# one pseudo game id per team-game so lost-minutes logic sees a single game per team
P["game_id"] = P.apply(lambda r: 9_000_000_000 + 2 * int(r.team_id) , axis=1).astype("int64")
d = pd.concat([d, P[d.columns.intersection(P.columns)]], ignore_index=True).sort_values(["athlete_id", "game_date", "game_id"]).reset_index(drop=True)
d["home"] = (d.home_away == "home").astype(int); d["three"] = d.three_point_field_goals_made
STATS = {"points": "points", "rebounds": "rebounds", "assists": "assists", "fg3m": "three"}; g = d.groupby("athlete_id")
def sh(c, f): return g[c].transform(lambda s: f(s.shift(1)))
d["gp"] = g.cumcount(); d["rest"] = (d.game_date - g.game_date.shift(1)).dt.days.clip(upper=10)
d["m_ewm"] = sh("min", lambda s: s.ewm(alpha=.2).mean()); d["m10"] = sh("min", lambda s: s.rolling(10, min_periods=5).mean()); d["m3"] = sh("min", lambda s: s.rolling(3, min_periods=2).mean())
d["start_r"] = sh("starter", lambda s: s.astype(float).rolling(10, min_periods=3).mean())
for k, c in STATS.items():
    d[k + "_a10"] = sh(c, lambda s: s.rolling(10, min_periods=5).mean()); d[k + "_ewm"] = sh(c, lambda s: s.ewm(alpha=.12).mean()); d[k + "_a30"] = sh(c, lambda s: s.rolling(30, min_periods=10).mean()); d[k + "_pm"] = d[k + "_ewm"] / d.m_ewm.clip(lower=5)
tg = d[["team_id", "game_id", "game_date"]].drop_duplicates().sort_values(["team_id", "game_date", "game_id"]); tg["prev"] = tg.groupby("team_id").game_id.shift(1)
prev = d[["team_id", "game_id", "athlete_id", "m_ewm"]].rename(columns={"game_id": "prev", "m_ewm": "pm"}); pm = tg.merge(prev, on=["team_id", "prev"], how="inner"); pm = pm[pm.pm >= 18]
pm = pm.merge(d[["game_id", "team_id", "athlete_id"]].assign(here=1), on=["game_id", "team_id", "athlete_id"], how="left")
out = pm[pm.here.isna()].groupby(["team_id", "game_id"]).agg(lost_min=("pm", "sum"), n_out=("pm", "size")).reset_index()
lostnames = pm[pm.here.isna() & (pm.game_id >= 9_000_000_000)].merge(last[["athlete_display_name"]].reset_index(), on="athlete_id").groupby("team_id").apply(lambda x: list(zip(x.athlete_display_name, x.pm.round(0)))).to_dict()
d = d.merge(out, on=["team_id", "game_id"], how="left"); d[["lost_min", "n_out"]] = d[["lost_min", "n_out"]].fillna(0)
tm = d.groupby(["team_id", "game_id", "game_date"]).agg(pts=("points", "sum"), opp=("opponent_team_score", "first")).reset_index().sort_values(["team_id", "game_date"])
tm["off10"] = tm.groupby("team_id").pts.transform(lambda s: s.shift(1).rolling(10, min_periods=4).mean()); tm["def10"] = tm.groupby("team_id").opp.transform(lambda s: s.shift(1).rolling(10, min_periods=4).mean())
d = d.merge(tm[["team_id", "game_id", "off10"]], on=["team_id", "game_id"], how="left")
d = d.merge(tm[["team_id", "game_id", "def10"]].rename(columns={"team_id": "opponent_team_id", "def10": "opp_def10"}), on=["opponent_team_id", "game_id"], how="left")
d = d.merge(tm[["team_id", "game_id", "off10"]].rename(columns={"team_id": "opponent_team_id", "off10": "opp_off10"}), on=["opponent_team_id", "game_id"], how="left")
d["pos_g"] = (d.athlete_position_abbreviation == "G").astype(int); d["pos_c"] = (d.athlete_position_abbreviation == "C").astype(int)
base = ["gp", "rest", "m_ewm", "m10", "m3", "start_r", "home", "pos_g", "pos_c", "off10", "opp_def10", "opp_off10"]
d = d.dropna(subset=["m_ewm", "m10", "points_a10"]).reset_index(drop=True)
real = d[d.game_id < 9_000_000_000]; tn = d[d.game_id >= 9_000_000_000].copy(); print("train rows", len(real), "tonight rows", len(tn))
def fit_alpha(y, mu): return max(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-3)
def pover(mu, a, L): n = 1 / a; return nbinom.sf(np.floor(L), n, n / (n + mu))
def mk(): return H(loss="poisson", max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
MODEL = {}
for k, c in STATS.items():
    fs = base + [k + "_a10", k + "_ewm", k + "_a30", k + "_pm", "lost_min", "n_out"]
    tr0 = real[real.season < 2027]; ho = real[real.season == 2027]; m0 = mk().fit(tr0[fs], tr0[c]); mu_ho = m0.predict(ho[fs]); q = np.quantile(mu_ho, [1 / 3, 2 / 3])
    al = [fit_alpha(ho[c].values[(np.digitize(mu_ho, q) == t)], mu_ho[np.digitize(mu_ho, q) == t]) for t in range(3)]
    ap = [fit_alpha(ho[c].values[(np.digitize(ho[k + "_a10"].values, q) == t)], ho[k + "_a10"].values[np.digitize(ho[k + "_a10"].values, q) == t] + 1e-3) for t in range(3)]
    mf = mk().fit(real[fs], real[c]); tn["mu_" + k] = mf.predict(tn[fs]); tn["a_" + k] = [al[t] for t in np.digitize(tn["mu_" + k], q)]
    tn["mp_" + k] = tn[k + "_a10"] + 1e-3; tn["ap_" + k] = [ap[t] for t in np.digitize(tn["mp_" + k], q)]
    print(k, "alpha by tier", np.round(al, 3))
# ---------- Kalshi props vs model ----------
SER = {"KXNBAPTS": "points", "KXNBAREB": "rebounds", "KXNBAAST": "assists", "KXNBA3PT": "fg3m"}; tnx = tn.set_index("athlete_id"); props = []
for ser, k in SER.items():
    for m in K[ser]:
        if "26DEC25" not in m["ticker"]: continue
        nmx = nm(m["title"].split(":")[0]); cand = byname.get(nmx)
        if not cand: continue
        aid = max(cand)[1]
        if aid not in tnx.index: continue
        r = tnx.loc[aid]; thr = int(re.search(r"(\d+)\+", m["yes_sub_title"]).group(1)); L = thr - 0.5
        ya, yb, na, nb = dol(m, "yes_ask"), dol(m, "yes_bid"), dol(m, "no_ask"), dol(m, "no_bid")
        if None in (ya, na, yb): continue
        pm_ = float(pover(r["mu_" + k], r["a_" + k], L)); pp_ = float(pover(r["mp_" + k], r["ap_" + k], L))
        ey, en = pm_ - ya - fee(ya), (1 - pm_) - na - fee(na); eyp, enp = pp_ - ya - fee(ya), (1 - pp_) - na - fee(na)
        side, e, ep = ("YES", ey, eyp) if ey >= en else ("NO", en, enp); ask = ya if side == "YES" else na
        props.append(dict(player=players[aid]["name"], team=players[aid]["code"], opp=players[aid]["opp"], stat=k, line=f"{thr}+", side=side, ask=ask, bid_gap=round(ya - yb, 2), model=round(pm_, 3), plain=round(pp_, 3), mu=round(float(r["mu_" + k]), 1), a10=round(float(r[k + "_a10"]), 1), edge=round(e, 3), edge_plain=round(ep, 3), lost_min=float(r.lost_min), ticker=m["ticker"], vol=m.get("volume")))
pr = pd.DataFrame(props); pr.to_json("data/nba_props_20261225.json", orient="records")
ok = pr[(pr.ask >= 0.12) & (pr.ask <= 0.88) & (pr.bid_gap <= 0.08)].copy(); ok["conf"] = (ok.edge_plain > 0)
ok = ok.sort_values(["conf", "edge"], ascending=False)
print("\nTOP PROPS (model vs Kalshi ask; conf = plain last-10 average also says value)")
print(ok.head(25)[["player", "team", "stat", "line", "side", "ask", "model", "plain", "mu", "a10", "edge", "edge_plain", "lost_min"]].to_string(index=False))
print("\nlost rotation by team id (players in last game, absent from tonight's Kalshi market list):"); inv = {v: k for k, v in code2tid.items()}
for t, v in lostnames.items(): print(" ", inv.get(t, t), v)
