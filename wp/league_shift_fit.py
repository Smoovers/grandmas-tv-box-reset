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
        out.append((r.Date, ph, pd_, pa, mk, res, abs(eh + H - ea), r.Div))
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(eh - ea + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] = eh + k_ * (s - e); elo[ak] = ea - k_ * (s - e)

O = [x for x in out if x[4]]; print("matches", len(O))
import collections
def seg(name, rows):
    if len(rows) < 40: return
    mp = np.mean([r[0] for r in rows]); hit = np.mean([r[1] for r in rows]); mm = np.mean([r[2] for r in rows])
    print(f"{name:34s} n={len(rows):5d} model {mp:5.1%}  actual {hit:5.1%} (+-{1.96*math.sqrt(hit*(1-hit)/len(rows)):.1%})  market {mm:5.1%}")

import pandas as pd
cut = pd.Timestamp("2025-07-01"); LG = ["SC0","G1","N1","T1","P1","E0","SP1","I1","D1","F1","B1"]
def calls(rows):
    out = []
    for dt, ph, pd_, pa, mk, res, gap, dv in rows:
        for p, m, w in ((ph, mk[0], res == 0), (pa, mk[2], res == 2)):
            if p >= 0.6: out.append((dv, p, m, float(w)))
    return out
tr = calls([x for x in O if x[0] < cut]); te = calls([x for x in O if x[0] >= cut]); print("train calls", len(tr), "test calls", len(te))
shift = {}
for dv in LG:
    r = [x for x in tr if x[0] == dv]
    shift[dv] = (np.mean([x[3] for x in r]) - np.mean([x[1] for x in r])) * (len(r) / (len(r) + 150)) if r else 0      # shrunk toward 0
print({k: round(v, 3) for k, v in shift.items()})
def brier(f): return np.mean([(f(x) - x[3]) ** 2 for x in te])
print("TEST brier  model %.4f   model+league shift %.4f   market %.4f" % (brier(lambda x: x[1]), brier(lambda x: min(max(x[1] + shift[x[0]], .01), .99)), brier(lambda x: x[2])))
for dv in LG:
    r = [x for x in te if x[0] == dv]
    if len(r) >= 30: print(f"  {dv}: n={len(r):4d} test actual {np.mean([x[3] for x in r]):.1%}  model {np.mean([x[1] for x in r]):.1%}  +shift {np.mean([x[1]+shift[dv] for x in r]):.1%}  market {np.mean([x[2] for x in r]):.1%}")
json.dump({k: round(float(v), 4) for k, v in shift.items()}, open("wp/league_shift.json", "w"))
