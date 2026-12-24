"""Tonight NBA: ML = correct-only list (see nba_correct_rank.py). Props + spreads = correct AND value: p_fair >= .65 and edge >= .04 (spreads .03). Injury rules as in nba_correct_rank.py."""
import json, re, math, numpy as np, pandas as pd
from scipy.stats import norm
SIG = 12.5; fee = lambda p: math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100; dol = lambda m, k: float(m[k + "_dollars"]) if m.get(k + "_dollars") not in (None, "") else None
RISK = {"Marcus Smart", "Tari Eason", "Jalen Brunson", "Domantas Sabonis", "Jamison Battle"}
UP = {"PHI", "TOR", "OKC", "POR", "SAS", "MIN", "IND", "LAC", "GSW", "ATL", "DAL", "MIL", "MEM", "CHA", "HOU", "SAC", "PHX", "CHI"}
LIVE = {"CHA", "ORL", "DET", "ATL", "CLE", "WAS"}   # tipped ~4:10 PM PT
out = []
P = pd.read_json("data/nba_props_20261223.json")
for r in P.itertuples():
    if r.player in RISK: continue
    ya, yb = (r.ask, r.ask - r.bid_gap) if r.side == "YES" else (1 - r.ask + r.bid_gap, 1 - r.ask)
    for side, ask, pm, pp in (("YES", ya, r.model, r.plain), ("NO", 1 - yb, 1 - r.model, 1 - r.plain)):
        p = min(pm, pp)
        if side == "NO" and r.team in UP: p -= 0.08
        if r.player == "Baylor Scheierman": p = min(p, 0.58)       # bench role (26/29 games off bench, hit 5+ in half of them)
        out.append(dict(kind="PROP", pick=f"{r.player} {r.team} {r.stat} {r.line} {side}", team=r.team, opp=r.opp, ask=ask, p=p, edge=p - ask - fee(ask), note=f"model {pm:.2f} avg {pp:.2f}"))
G = pd.read_json("data/nba_games_20261223.json"); G["mid"] = (G.ask + G.bid) / 2; K = json.load(open("data/nba_slate.json")); mub, muk = {}, {}
for g, x in G.groupby("game"):
    a, h = g.split(" @ "); xh = x[x.team == h]; b = xh.book.iloc[0]
    if b == b: mub[(a, h)] = SIG * norm.ppf(b); muk[(a, h)] = SIG * norm.ppf(float(xh.mid.iloc[0]))
for m in K["KXNBASPREAD"]:
    if "26DEC23" not in m["ticker"]: continue
    code = m["event_ticker"].split("-")[1][7:]; a, h = code[:3], code[3:]; mm = re.search(r"wins by over ([\d\.]+)", m["title"]); ya, na = dol(m, "yes_ask"), dol(m, "no_ask")
    if not mm or ya is None or na is None or (a, h) not in mub: continue
    x = float(mm.group(1)); team = m["ticker"].split("-")[-1][:3]; s = 1 if team == h else -1
    pb = float(1 - norm.cdf((x - s * mub[(a, h)]) / SIG)); pk = float(1 - norm.cdf((x - s * muk[(a, h)]) / SIG))
    for side, ask, p in (("YES", ya, min(pb, pk)), ("NO", na, 1 - max(pb, pk))):
        out.append(dict(kind="SPREAD", pick=f"{team} {'wins' if side=='YES' else 'does NOT win'} by over {x:g} ({a}@{h})", team=h, opp=a, ask=ask, p=p, edge=p - ask - fee(ask), note=f"books {pb:.2f} Kalshi-ml {pk:.2f}"))
R = pd.DataFrame(out); R["live"] = R.team.isin(LIVE) | R.opp.isin(LIVE)
C = R[(R.p >= .65) & (R.ask >= .15) & (R.ask <= .92) & (R.edge >= .04) & (R.p - R.ask <= .15)].copy(); C["score"] = C.p * C.edge
C.sort_values("score", ascending=False).to_json("data/nba_combined_rank_20261223.json", orient="records")
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(len(C)); print(C[~C.live].sort_values("score", ascending=False).head(16)[["kind", "pick", "ask", "p", "edge", "note"]].round(2).to_string(index=False))
print("\nLIVE (started):"); print(C[C.live].sort_values("score", ascending=False).head(5)[["pick", "ask", "p", "edge"]].round(2).to_string(index=False))
