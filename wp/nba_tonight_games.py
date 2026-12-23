"""Tonight's NBA game lines: margin-Elo (ours) + 9-book consensus vs Kalshi winner/spread/total asks. usage: python3 -I wp/nba_tonight_games.py /tmp/nbap"""
import sys, json, math, re, numpy as np, pandas as pd
from scipy.stats import norm
D = sys.argv[1]; fee = lambda p: math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100
d = pd.concat([pd.read_parquet(f"{D}/pb{y}.parquet") for y in range(2022, 2028)]); d = d[(d.season_type == 2) & (d.did_not_play == False)]
tg = d.groupby(["game_id", "season", "game_date", "team_id"]).agg(pts=("points", "sum"), opp=("opponent_team_score", "first"), home=("home_away", "first")).reset_index().sort_values(["game_date", "game_id"])
G = tg[tg.home == "home"].merge(tg[tg.home == "away"], on="game_id", suffixes=("_h", "_a")); G = G.sort_values(["game_date_h", "game_id"])
R = {}; HFA = 100.0; ses = None; hist = []
for r in G.itertuples():
    if r.season_h != ses:
        ses = r.season_h; R = {k: 0.7 * v + 0.3 * 1500 for k, v in R.items()}
    eh, ea = R.get(r.team_id_h, 1500.0), R.get(r.team_id_a, 1500.0); diff = eh - ea + HFA; p = 1 / (1 + 10 ** (-diff / 400)); mov = r.pts_h - r.pts_a
    hist.append((r.season_h, p, 1.0 if mov > 0 else 0.0))
    k = 20 * (abs(mov) + 3) ** 0.8 / (7.5 + 0.006 * abs(diff)) * (1 if (mov > 0) == (diff > 0) else 1)
    delta = k * ((1.0 if mov > 0 else 0.0) - p); R[r.team_id_h] = eh + delta; R[r.team_id_a] = ea - delta
h = pd.DataFrame(hist, columns=["s", "p", "y"]); h27 = h[h.s >= 2026]; print("Elo check, seasons 2026-27 log loss", round(float((-(h27.y * np.log(h27.p) + (1 - h27.y) * np.log(1 - h27.p))).mean()), 4), "vs coin 0.6931, n", len(h27))
cur = d[d.season == 2027].drop_duplicates("team_id", keep="last")
NICK = dict(ATL="Hawks", BOS="Celtics", BKN="Nets", CHA="Hornets", CHI="Bulls", CLE="Cavaliers", DAL="Mavericks", DEN="Nuggets", DET="Pistons", GSW="Warriors", HOU="Rockets", IND="Pacers", LAC="Clippers", LAL="Lakers", MEM="Grizzlies", MIA="Heat", MIL="Bucks", MIN="Timberwolves", NOP="Pelicans", NYK="Knicks", OKC="Thunder", ORL="Magic", PHI="76ers", PHX="Suns", POR="Trail Blazers", SAC="Kings", SAS="Spurs", TOR="Raptors", UTA="Jazz", WAS="Wizards")
tid = {c: int(cur[cur.team_name.str.contains(n, case=False, regex=False)].team_id.iloc[0]) for c, n in NICK.items()}
K = json.load(open("data/nba_slate.json")); S = json.load(open("state.json"))["odds_cache"]["NBA"]["games"]
dol = lambda m, k: float(m[k + "_dollars"]) if m.get(k + "_dollars") not in (None, "") else None
book = {}
for g in S:
    for t, p in g["probs"].items():
        if t != "_books": book[(g["commence_time"][:10], t)] = p
def bookp(code):    # match nickname inside full team name
    for (dt, t), p in book.items():
        if NICK[code] in t and dt in ("2026-12-24", "2026-12-23"): return p
SIG = 12.5; rows = []; ev = {}
for m in K["KXNBAGAME"]:
    if "26DEC23" in m["ticker"]: ev.setdefault(m["event_ticker"], []).append(m)
for e, ms in ev.items():
    code = e.split("-")[1][7:]; away, home = code[:3], code[3:]
    eh, ea = R[tid[home]], R[tid[away]]; ph_elo = 1 / (1 + 10 ** (-(eh - ea + HFA) / 400)); mu_elo = (eh - ea + HFA) / 28.0
    pbh, pba = bookp(home), bookp(away); mu_book = SIG * norm.ppf(pbh) if pbh else mu_elo
    mu = 0.5 * (mu_elo + mu_book)
    for m in ms:
        side = m["ticker"].split("-")[-1]; ya, yb, na = dol(m, "yes_ask"), dol(m, "yes_bid"), dol(m, "no_ask")
        if ya is None: continue
        pe = ph_elo if side == home else 1 - ph_elo; pb = (pbh if side == home else pba); fairb = 0.5 * (pe + pb) if pb else pe
        rows.append(dict(game=f"{away} @ {home}", team=side, ask=ya, bid=yb, elo=round(pe, 3), book=pb, blend=round(fairb, 3), edge_blend=round(fairb - ya - fee(ya), 3), edge_elo=round(pe - ya - fee(ya), 3), edge_book=round(pb - ya - fee(ya), 3) if pb else None, mu_home=round(mu, 1)))
W = pd.DataFrame(rows); W.to_json("data/nba_games_20261223.json", orient="records")
W["agree"] = (W.edge_elo > 0) & (W.edge_book.fillna(0) > 0)
print(W.sort_values("edge_blend", ascending=False)[["game", "team", "ask", "elo", "book", "blend", "edge_blend", "edge_elo", "edge_book", "agree"]].head(14).to_string(index=False))
# spreads / totals
sp = []
for m in K["KXNBASPREAD"]:
    if "26DEC23" not in m["ticker"]: continue
    code = m["event_ticker"].split("-")[1][7:]; away, home = code[:3], code[3:]; mm = re.search(r"([\w\. ]+) wins by over ([\d\.]+)", m["title"])
    if not mm: continue
    ya, na = dol(m, "yes_ask"), dol(m, "no_ask")
    if ya is None: continue
    x = float(mm.group(2)); team = m["ticker"].split("-")[-1][:3]; hit = team == home
    mu_h = W[W.game == f"{away} @ {home}"].mu_home.iloc[0]; mu_t = mu_h if hit else -mu_h; p = float(1 - norm.cdf((x - mu_t) / SIG))
    ey, en = p - ya - fee(ya), (1 - p) - na - fee(na); sd, e = ("YES", ey) if ey >= en else ("NO", en)
    sp.append(dict(game=f"{away} @ {home}", mkt=m["title"], side=sd, ask=ya if sd == "YES" else na, model=round(p, 3), edge=round(e, 3), mu_home=mu_h))
SP = pd.DataFrame(sp); SP = SP[(SP.ask >= 0.12) & (SP.ask <= 0.88)].sort_values("edge", ascending=False); print("\nSPREAD markets (mu margin = avg of Elo and book-implied, sd 12.5)"); print(SP.head(10).to_string(index=False))
SP.to_json("data/nba_spreads_20261223.json", orient="records")
