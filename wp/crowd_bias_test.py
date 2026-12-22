"""Two 'square crowd' tests from the field guide on closing prices, 11 leagues: (A) favorite-longshot bias, (B) last-match blowout overreaction."""
import numpy as np, pandas as pd
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv")); D["Date"] = pd.to_datetime(D["Date"], errors="coerce")
LG = {"E0", "SP1", "D1", "I1", "F1", "N1", "P1", "T1", "SC0", "B1", "G1"}
D = D[D.Div.isin(LG)].dropna(subset=["Date", "FTHG", "FTAG"]).sort_values("Date").reset_index(drop=True)
def odds(r):
    for pre in ("PSC", "AvgC", "B365C"):
        try:
            o = [float(r[f"{pre}{x}"]) for x in "HDA"]
            if all(x > 1 for x in o): return o
        except Exception: pass
rows = []; last = {}
for i, r in D.iterrows():
    o = odds(r); hk, ak = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam); gd = r.FTHG - r.FTAG
    if o:
        q = [1 / x for x in o]; p = [x / sum(q) for x in q]; res = 0 if gd > 0 else 1 if gd == 0 else 2
        rows.append(dict(date=r.Date, p=p, o=o, res=res, lh=last.get(hk), la=last.get(ak)))
    last[hk] = gd; last[ak] = -gd
R = pd.DataFrame(rows); print("matches with closing odds:", len(R), R.date.min().date(), R.date.max().date())
S = []   # one row per side
for r in R.itertuples():
    for j in range(3): S.append((r.date, j, r.p[j], r.o[j], 1.0 if r.res == j else 0.0))
S = pd.DataFrame(S, columns=["date", "side", "p", "odds", "hit"]); S["bin"] = pd.cut(S.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0])
for nm, sub in (("ALL", S), ("pre-2023-07", S[S.date < "2023-07-01"]), ("2023-07+", S[S.date >= "2023-07-01"])):
    g = sub.groupby("bin", observed=True).agg(n=("hit", "size"), implied=("p", "mean"), actual=("hit", "mean"), roi=("hit", lambda h: 0))
    g["roi"] = sub.groupby("bin", observed=True).apply(lambda d: (d.hit * d.odds - 1).mean())
    print(f"\n(A) {nm}: market implied vs actual by price bucket (roi = bet 1 at the closing line incl. its margin)"); print(g.round(3).to_string())
# B) blowout: team's previous match margin vs this match residual of that team's win (+0.5 draw) vs market
B = []
for r in R.itertuples():
    for lastgd, p_win, p_draw, win in ((r.lh, r.p[0], r.p[1], r.res == 0), (r.la, r.p[2], r.p[1], r.res == 2)):
        if lastgd is None: continue
        sc = (1.0 if win else 0.5 if r.res == 1 else 0.0); ex = p_win + 0.5 * p_draw
        B.append((r.date, lastgd, sc - ex))
B = pd.DataFrame(B, columns=["date", "lastgd", "resid"]); B["grp"] = pd.cut(B.lastgd, [-99, -3, -1, 0, 2, 99], labels=["lost by 3+", "lost by 1-2", "drew", "won by 1-2", "won by 3+"], right=True)
print("\n(B) result vs closing price by the team's PREVIOUS match (resid = actual score - market expected; + means market underrated them)")
g = B.groupby("grp", observed=True).resid.agg(["size", "mean", "std"]); g["se"] = g["std"] / np.sqrt(g["size"]); print(g[["size", "mean", "se"]].round(4).to_string())
