"""Mixed 'be correct' ranking for tonight: ML + spreads + props ranked by conservative P(hit), injuries applied. Not value-based."""
import json, re, numpy as np, pandas as pd
from scipy.stats import norm
SIG = 12.5; dol = lambda m, k: float(m[k + "_dollars"]) if m.get(k + "_dollars") not in (None, "") else None
RISK = {"Marcus Smart", "Tari Eason", "Jalen Brunson", "Domantas Sabonis", "Jamison Battle"}   # questionable on the 12/23 report -> excluded
UP = {"PHI", "TOR", "OKC", "POR", "SAS", "MIN", "IND", "LAC", "GSW", "ATL", "DAL", "MIL", "MEM", "CHA", "HOU", "SAC"}  # teams with key players out: unders get -0.08
out = []
# ML: conservative = min(Kalshi mid, book consensus); Elo ignored (no injury info)
G = pd.read_json("data/nba_games_20261223.json"); G["mid"] = (G.ask + G.bid) / 2; G["p"] = np.minimum(G.mid, G.book.fillna(G.mid))
for r in G.itertuples():
    if r.p >= .5: out.append(dict(kind="ML", pick=f"{r.team} to win ({r.game})", ask=r.ask, p=r.p, note=f"Kalshi {r.mid:.2f}, books {r.book:.2f}"))
# spreads: margin implied by market (ML mid + books), normal sd 12.5; conservative = min(Kalshi mid, model)
K = json.load(open("data/nba_slate.json")); mu = {}
for g, x in G.groupby("game"):
    a, h = g.split(" @ "); ph = float(x[x.team == h].mid.iloc[0]); pb = x[x.team == h].book.iloc[0]; ph = (ph + (pb if pb == pb else ph)) / 2; mu[(a, h)] = SIG * norm.ppf(ph)
for m in K["KXNBASPREAD"]:
    if "26DEC23" not in m["ticker"]: continue
    code = m["event_ticker"].split("-")[1][7:]; a, h = code[:3], code[3:]; mm = re.search(r"wins by over ([\d\.]+)", m["title"])
    ya, yb, na, nb = dol(m, "yes_ask"), dol(m, "yes_bid"), dol(m, "no_ask"), dol(m, "no_bid")
    if not mm or None in (ya, yb, na, nb) or (a, h) not in mu: continue
    x = float(mm.group(1)); team = m["ticker"].split("-")[-1][:3]; mt = mu[(a, h)] if team == h else -mu[(a, h)]; pm = float(1 - norm.cdf((x - mt) / SIG)); mid = (ya + yb) / 2
    for side, ask, pmod, pmk in (("YES", ya, pm, mid), ("NO", na, 1 - pm, 1 - mid)):
        out.append(dict(kind="SPREAD", pick=f"{team} {'wins' if side=='YES' else 'does NOT win'} by over {x:g} ({a}@{h})", ask=ask, p=min(pmod, pmk), note=f"model {pmod:.2f}, Kalshi {pmk:.2f}"))
# props: both sides reconstructed; conservative = min(model, last-10 plain, Kalshi mid)
P = pd.read_json("data/nba_props_20261223.json")
for r in P.itertuples():
    if r.player in RISK: continue
    ya, yb = (r.ask, r.ask - r.bid_gap) if r.side == "YES" else (1 - r.ask + r.bid_gap, 1 - r.ask)
    for side, ask, pm, pp, mid in (("YES", ya, r.model, r.plain, (ya + yb) / 2), ("NO", 1 - yb, 1 - r.model, 1 - r.plain, 1 - (ya + yb) / 2)):
        p = min(pm, pp, mid)
        if side == "NO" and r.team in UP: p -= 0.08
        out.append(dict(kind="PROP", pick=f"{r.player} ({r.team}) {r.stat} {r.line} {side}", ask=ask, p=p, note=f"model {pm:.2f}, avg {pp:.2f}, mkt {mid:.2f}" + (", usage-up -8" if side == "NO" and r.team in UP else "")))
R = pd.DataFrame(out); R = R[(R.ask <= .92) & (R.ask >= .15) & (R.p >= .65)].sort_values("p", ascending=False)
R.to_json("data/nba_correct_rank_20261223.json", orient="records")
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(R.head(20)[["kind", "pick", "ask", "p", "note"]].round(2).to_string(index=False))
for k in ("ML", "SPREAD", "PROP"): print("\n", k); print(R[R.kind == k].head(7)[["pick", "ask", "p", "note"]].round(2).to_string(index=False))
