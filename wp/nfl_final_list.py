"""Final pregame list for one NFL game: props (tested models + shrunk new-starter QB), TD ladder, game lines vs a simulated score distribution. Read-only, paper research.
Rules applied: returning/questionable-return players capped at 55% (so Dell drops), model-vs-market gap over 15 pts = no action, new-starter QB shrunk (k=5), no opponent-vs-position, no weather/red-zone/long-history features (tested, no gain).
Usage: python3 -I wp/nfl_final_list.py     reads data/nfl_hou_phi.json (fresh prices)"""
import json, re, math, numpy as np, pandas as pd
from scipy.stats import poisson
K = json.load(open("data/nfl_hou_phi.json")); fee = lambda p: math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100
def find(ser, player, line):
    for r in K.get(ser, []):
        if (r["yes_sub_title"] or "").startswith(f"{player}: {line}+"): return float(r["yes_bid_dollars"]), float(r["yes_ask_dollars"]), r["ticker"]
# (label, series, player, line, side, p_yes_fair, source)
P = [("Marks under 5 rec", "KXNFLREC", "Woody Marks", 5, "NO", .11, "model"), ("Hutchinson under 70 rec yds", "KXNFLRECYDS", "Xavier Hutchinson", 70, "NO", .16, "model"),
     ("Collins under 100 rec yds", "KXNFLRECYDS", "Nico Collins", 100, "NO", .17, "model"), ("Marks under 70 rush yds", "KXNFLRSHYDS", "Woody Marks", 70, "NO", .14, "model"),
     ("Collins under 7 rec", "KXNFLREC", "Nico Collins", 7, "NO", .17, "model"), ("Stroud 150+ pass yds", "KXNFLPASSYDS", "C.J. Stroud", 150, "YES", .82, "model"),
     ("Lemon 10+ rec yds", "KXNFLRECYDS", "Makai Lemon", 10, "YES", .87, "model+sim"), ("McKee 14+ completions", "KXNFLPASSCOMP", "Tanner McKee", 14, "YES", .90, "shrunk"),
     ("McKee 27+ attempts", "KXNFLPASSATT", "Tanner McKee", 27, "YES", .85, "shrunk"), ("Stroud 225+ pass yds", "KXNFLPASSYDS", "C.J. Stroud", 225, "YES", .54, "model"),
     ("Lemon 30+ rec yds", "KXNFLRECYDS", "Makai Lemon", 30, "YES", .55, "model+sim"), ("Stroud 29+ attempts", "KXNFLPASSATT", "C.J. Stroud", 29, "YES", .75, "model"),
     ("McKee 19+ completions", "KXNFLPASSCOMP", "Tanner McKee", 19, "YES", .66, "shrunk"), ("McKee 32+ attempts", "KXNFLPASSATT", "Tanner McKee", 32, "YES", .65, "shrunk"),
     ("Stroud 1+ pass TD", "KXNFLPASSTDS", "C.J. Stroud", 1, "NO", .70, "3 models"), ("Stroud 2+ pass TD", "KXNFLPASSTDS", "C.J. Stroud", 2, "NO", .33, "3 models"),
     ("Marks anytime TD", "KXNFLTD", "Woody Marks", 1, "NO", .26, "model (weak)"), ("Tank Dell 25+ rec yds (Q, returning: cap 55%)", "KXNFLRECYDS", "Tank Dell", 25, "YES", .55, "capped")]
rows = []
for lab, ser, pl, ln, side, py, src in P:
    f = find(ser, pl, ln)
    if not f: rows.append(dict(bet=lab, note="market not found")); continue
    yb, ya, tk = f; p = py if side == "YES" else 1 - py; ask = ya if side == "YES" else 1 - yb
    rows.append(dict(bet=lab + f" [{side}]", p_hit=round(p, 2), ask=round(ask, 2), edge=round(100 * (p - ask - fee(ask))), gap=round(100 * (p - ask)), src=src))
R = pd.DataFrame(rows); R["flag"] = np.where(R.gap.abs() > 15, "GAP>15: no action", ""); pd.set_option("display.width", 220)
print("BE RIGHT (ranked by chance to hit):"); print(R[R.p_hit >= .75].sort_values("p_hit", ascending=False).to_string(index=False))
print("EDGE (ranked by edge after fees):"); print(R[(R.p_hit < .75) | (R.edge >= 4)].sort_values("edge", ascending=False).to_string(index=False))
# ---- game lines: simulate points from the tested team-TD lambdas + field goals
rng = np.random.default_rng(7); n = 200000; H, A = 2.31, 1.37   # HOU, PHI offensive TDs (nfl_deep.py)
hp = 7 * rng.poisson(H, n) + 3 * rng.poisson(1.6, n); ap = 7 * rng.poisson(A, n) + 3 * rng.poisson(1.4, n); mar = hp - ap; tot_ = hp + ap
print("sim mean pts HOU %.1f PHI %.1f total %.1f margin %.1f; P(HOU win) %.2f" % (hp.mean(), ap.mean(), tot_.mean(), mar.mean(), (mar > 0).mean() + 0.5 * (mar == 0).mean()))
G = []
for r in K.get("KXNFLTOTAL", []):
    m = re.search(r"Over ([\d.]+)", r["yes_sub_title"] or "")
    if m: x = float(m.group(1)); p = (tot_ > x).mean(); ya, yb = float(r["yes_ask_dollars"]), float(r["yes_bid_dollars"]); G.append(("TOTAL over %s" % x, p, ya, yb))
for r in K.get("KXNFLSPREAD", []):
    m = re.match(r"(Houston|Philadelphia).*?over ([\d.]+)", r["yes_sub_title"] or "")
    if m: x = float(m.group(2)); p = ((mar > x) if m.group(1) == "Houston" else (-mar > x)).mean(); ya, yb = float(r["yes_ask_dollars"]), float(r["yes_bid_dollars"]); G.append(("%s wins by over %s" % (m.group(1), x), p, ya, yb))
rows = []
for lab, p, ya, yb in G:
    ey = p - ya - fee(ya); en = (1 - p) - (1 - yb) - fee(1 - yb)
    if max(ey, en) >= .04 and 0.1 < p < 0.9: rows.append(dict(line=lab, sim=round(p, 2), yes_ask=ya, yes_bid=yb, edge_yes=round(100 * ey), edge_no=round(100 * en)))
print("GAME LINES where the sim differs from Kalshi by 4+ edge pts:"); print(pd.DataFrame(rows).sort_values("line").to_string(index=False) if rows else "none")
