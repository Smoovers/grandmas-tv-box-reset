"""Grade last night's NBA prop snapshot: for every Kalshi prop market priced on the slate, did the player clear the line, and who was closer, our model or Kalshi's mid?
snap:   python3 -I wp/nba_props_grade.py snap 20261223        (writes data/nba_props_snapshot_<date>.json from data/nba_props_<date>.json + data/nba_slate.json)
grade:  python3 -I wp/nba_props_grade.py grade 20261223 /tmp/nbap   (needs fresh pb2027.parquet incl. that night's games)"""
import sys, json, re, unicodedata, numpy as np, pandas as pd
mode, dt = sys.argv[1], sys.argv[2]
def dol(m, k): return float(m[k + "_dollars"]) if m.get(k + "_dollars") not in (None, "") else None
if mode == "snap":
    P = pd.read_json(f"data/nba_props_{dt}.json"); K = json.load(open("data/nba_slate.json")); mid = {}
    for s in ("KXNBAPTS", "KXNBAREB", "KXNBAAST", "KXNBA3PT"):
        for m in K[s]:
            ya, yb = dol(m, "yes_ask"), dol(m, "yes_bid")
            if ya is not None and yb is not None: mid[m["ticker"]] = (ya + yb) / 2
    P["kmid"] = P.ticker.map(mid); P["p_yes"] = P.model; P["plain_yes"] = P.plain
    P = P.dropna(subset=["kmid"]); P[["ticker", "player", "team", "stat", "line", "p_yes", "plain_yes", "kmid"]].to_json(f"data/nba_props_snapshot_{dt}.json", orient="records")
    print("snapshot", len(P), "| mean model P(yes)", round(P.p_yes.mean(), 4), "mean Kalshi mid", round(P.kmid.mean(), 4), "mean plain", round(P.plain_yes.mean(), 4))
    for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01)):
        s = P[(P.kmid >= lo) & (P.kmid < hi)]; print(f"  Kalshi mid {lo:.2f}-{hi:.2f}: n={len(s):4d} Kalshi {s.kmid.mean():.3f} model {s.p_yes.mean():.3f} plain {s.plain_yes.mean():.3f}")
else:
    S = pd.read_json(f"data/nba_props_snapshot_{dt}.json"); D = sys.argv[3]; d = pd.concat([pd.read_parquet(f"{D}/pb2027.parquet")]); d = d[d.game_date.astype(str).str[:10] == f"{dt[:4]}-{dt[4:6]}-{dt[6:]}"]
    nm = lambda s: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()).replace(" jr", "").replace(" ii", "").strip()
    d["k"] = d.athlete_display_name.map(nm); col = {"points": "points", "rebounds": "rebounds", "assists": "assists", "fg3m": "three_point_field_goals_made"}; out = []
    for r in S.itertuples():
        x = d[d.k == nm(r.player)]
        if not len(x) or x.did_not_play.iloc[0]: continue
        y = float(x[col[r.stat]].iloc[0]) >= int(r.line.rstrip("+")); out.append((r.p_yes, r.plain_yes, r.kmid, float(y), r.stat))
    G = pd.DataFrame(out, columns=["m", "p", "k", "y", "stat"]); br = lambda c: float(((G[c] - G.y) ** 2).mean())
    print(f"graded {len(G)} props | hit rate {G.y.mean():.3f} | Brier model {br('m'):.4f} plain {br('p'):.4f} Kalshi mid {br('k'):.4f} (lower is better)")
    for s, x in G.groupby("stat"): print(f"  {s}: n={len(x)} Brier model {((x.m-x.y)**2).mean():.4f} Kalshi {((x.k-x.y)**2).mean():.4f} | mean said model {x.m.mean():.3f} Kalshi {x.k.mean():.3f} hit {x.y.mean():.3f}")
