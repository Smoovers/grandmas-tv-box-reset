"""How good are 'outright win' and 'not lose' calls from the Elo-Poisson model? Replay Elo in time order on football-data, then score only 2023-07+ matches.
Hit rate vs what the model said vs what the closing market said."""
import json, math, numpy as np, pandas as pd
from scipy.stats import poisson
M = json.load(open("wp/soccer_model.json")); a1, a2, c, H = M["a1"], M["a2"], M["c"], M["H"]
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv"))
D["Date"] = pd.to_datetime(D["Date"], errors="coerce", dayfirst=False)
D = D.dropna(subset=["Date", "FTHG", "FTAG", "HomeTeam", "AwayTeam"]).sort_values("Date")
LG = {"E0", "SP1", "D1", "I1", "F1", "N1", "P1", "T1", "SC0", "B1", "G1"}; D = D[D.Div.isin(LG)]
print("matches", len(D), D.Date.min().date(), D.Date.max().date())
elo = {}; out = []; k = np.arange(10)
for r in D.itertuples():
    hk, ak = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam); eh, ea = elo.get(hk, 1450.0), elo.get(ak, 1450.0)
    if r.Date >= pd.Timestamp("2023-07-01"):
        d = (eh + H - ea) / 400; P = np.outer(poisson.pmf(k, math.exp(a1 + c * d)), poisson.pmf(k, math.exp(a2 - c * d)))
        ph, pd_, pa = P[np.tril_indices(10, -1)].sum(), np.trace(P), P[np.triu_indices(10, 1)].sum(); t = ph + pd_ + pa; ph, pd_, pa = ph / t, pd_ / t, pa / t
        mk = None
        for pre in ("PSC", "AvgC", "B365C"):
            try:
                o = [float(getattr(r, f"{pre}{x}")) for x in "HDA"]
                if all(x > 1 for x in o): q = [1 / x for x in o]; mk = [x / sum(q) for x in q]; break
            except Exception: pass
        res = 0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2
        out.append((r.Date, ph, pd_, pa, mk, res, min(eh, ea), len(out)))
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(eh - ea + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] = eh + k_ * (s - e); elo[ak] = ea - k_ * (s - e)
O = [x for x in out if x[4]]; print("scored matches with closing odds:", len(O))
def rep(name, calls):
    if not calls: return
    n = len(calls); mp = np.mean([x[0] for x in calls]); hit = np.mean([x[1] for x in calls]); mm = np.mean([x[2] for x in calls])
    se = math.sqrt(hit * (1 - hit) / n)
    print(f"{name:34s} n={n:5d}  model said {mp:5.1%}  actually {hit:5.1%} (±{1.96*se:.1%})  market said {mm:5.1%}")
print("\n-- OUTRIGHT WIN (team wins)")
for thr in (0.55, 0.65, 0.75):
    calls = []; calls_ag = []
    for dt, ph, pd_, pa, mk, res, mn, i in O:
        for side, p, m, w in ((0, ph, mk[0], res == 0), (2, pa, mk[2], res == 2)):
            if p >= thr: calls.append((p, w, m)); (calls_ag.append((p, w, m)) if m >= thr - 0.05 else None)
    rep(f"model win >= {thr:.0%}", calls); rep(f"  ...and market also >= {thr-.05:.0%}", calls_ag)
print("\n-- NOT LOSE (win or draw = NO on the opponent winning)")
for thr in (0.75, 0.82, 0.90):
    calls = []; calls_ag = []
    for dt, ph, pd_, pa, mk, res, mn, i in O:
        for p, m, w in ((ph + pd_, mk[0] + mk[1], res in (0, 1)), (pa + pd_, mk[2] + mk[1], res in (1, 2))):
            if p >= thr: calls.append((p, w, m)); (calls_ag.append((p, w, m)) if m >= thr - 0.05 else None)
    rep(f"model not-lose >= {thr:.0%}", calls); rep(f"  ...and market also >= {thr-.05:.0%}", calls_ag)
print("\n-- Where model and market DISAGREE on a not-lose call (model >= 82% but market < 75%): who is right?")
calls = []
for dt, ph, pd_, pa, mk, res, mn, i in O:
    for p, m, w in ((ph + pd_, mk[0] + mk[1], res in (0, 1)), (pa + pd_, mk[2] + mk[1], res in (1, 2))):
        if p >= 0.82 and m < 0.75: calls.append((p, w, m))
rep("model>=82% market<75%", calls)
