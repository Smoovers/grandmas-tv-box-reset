"""Jacob: 'their draws and losses are highly competitive'. Do teams that draw/lose narrowly a lot draw MORE than the model says (=> not-lose bets are underpriced)?"""
import json, math, numpy as np, pandas as pd
from collections import defaultdict, deque
from scipy.stats import poisson
M = json.load(open("wp/soccer_model.json")); a1, a2, c, H = M["a1"], M["a2"], M["c"], M["H"]; RHO = json.load(open("wp/dc_model.json"))["rho"]
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv")); D["Date"] = pd.to_datetime(D["Date"], errors="coerce")
D = D.dropna(subset=["Date", "FTHG", "FTAG", "HomeTeam", "AwayTeam"]).sort_values("Date"); D = D[D.Div.isin({"E0", "SP1", "D1", "I1", "F1", "N1", "P1", "T1", "SC0", "B1", "G1"})]
k = np.arange(8); elo = {}; dres = defaultdict(lambda: deque(maxlen=16)); narrow = defaultdict(lambda: deque(maxlen=16)); rows = []
def pdraw(l1, l2):
    P = np.outer(poisson.pmf(k, l1), poisson.pmf(k, l2)); P[0, 0] *= 1 - l1 * l2 * RHO; P[0, 1] *= 1 + l1 * RHO; P[1, 0] *= 1 + l2 * RHO; P[1, 1] *= 1 - RHO; P /= P.sum(); return float(np.trace(P))
for r in D.itertuples():
    hk, ak = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam); eh, ea = elo.get(hk, 1450.0), elo.get(ak, 1450.0)
    d = (eh + H - ea) / 400; l1, l2 = math.exp(a1 + c * d), math.exp(a2 - c * d); pdw = pdraw(l1, l2); drew = float(r.FTHG == r.FTAG)
    if r.Date >= pd.Timestamp("2016-07-01") and len(dres[hk]) >= 10 and len(dres[ak]) >= 10:
        rows.append((r.Date, drew - pdw, np.mean(dres[hk]) + np.mean(dres[ak]), np.mean(narrow[hk]) + np.mean(narrow[ak])))
    dres[hk].append(drew - pdw); dres[ak].append(drew - pdw); nar = float(abs(r.FTHG - r.FTAG) <= 1); narrow[hk].append(nar - 0.62); narrow[ak].append(nar - 0.62)
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(eh - ea + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] = eh + k_ * (s - e); elo[ak] = ea - k_ * (s - e)
X = pd.DataFrame(rows, columns=["date", "res", "draw_prone", "narrow"]); tr, te = X[X.date < "2023-07-01"], X[X.date >= "2023-07-01"]; print("train", len(tr), "test", len(te))
for f, nm in (("draw_prone", "both teams' recent draw excess (last 16)"), ("narrow", "both teams' recent narrow-result excess (<=1 goal margin)")):
    for lab, S in (("train", tr), ("test", te)):
        A = np.c_[np.ones(len(S)), S[f]]; b, *_ = np.linalg.lstsq(A, S.res, rcond=None); r_ = S.res - A @ b; se = math.sqrt(r_.var() / ((S[f] - S[f].mean()) ** 2).sum())
        print(f"{nm:62s} {lab:5s} coef {b[1]:+.3f} (t={b[1]/se:+.1f})")
q = te.draw_prone.quantile([0.8]).iloc[0]; hi = te[te.draw_prone >= q]; lo = te[te.draw_prone <= te.draw_prone.quantile(0.2)]
print("TEST: draw-prone matchups (top 20%%) actual draw rate minus model: %+.1f pts (n=%d)   least draw-prone (bottom 20%%): %+.1f pts" % (100 * hi.res.mean(), len(hi), 100 * lo.res.mean()))
