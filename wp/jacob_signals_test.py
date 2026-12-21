"""Test Jacob's reads out of time: does a team's recent home/road performance, or form vs rating, predict results beyond Elo?
residual = actual goal diff - Elo-expected goal diff. Features are rolling averages of PAST residuals only."""
import json, math, numpy as np, pandas as pd
from collections import defaultdict, deque
M = json.load(open("wp/soccer_model.json")); a1, a2, c, H = M["a1"], M["a2"], M["c"], M["H"]
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv")); D["Date"] = pd.to_datetime(D["Date"], errors="coerce")
D = D.dropna(subset=["Date", "FTHG", "FTAG", "HomeTeam", "AwayTeam"]).sort_values("Date")
D = D[D.Div.isin({"E0", "SP1", "D1", "I1", "F1", "N1", "P1", "T1", "SC0", "B1", "G1"})]
elo = {}; hist_all = defaultdict(lambda: deque(maxlen=8)); hist_home = defaultdict(lambda: deque(maxlen=10)); hist_away = defaultdict(lambda: deque(maxlen=10)); rows = []
for r in D.itertuples():
    hk, ak = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam); eh, ea = elo.get(hk, 1450.0), elo.get(ak, 1450.0)
    d = (eh + H - ea) / 400; l1, l2 = math.exp(a1 + c * d), math.exp(a2 - c * d); res = (r.FTHG - r.FTAG) - (l1 - l2)
    mean = lambda q: float(np.mean(q)) if len(q) >= 5 else np.nan
    if r.Date >= pd.Timestamp("2016-07-01"):
        rows.append((r.Date, res, mean(hist_all[hk]) - mean(hist_all[ak]), mean(hist_home[hk]), mean(hist_away[ak]), l1 - l2, abs(eh + H - ea)))
    hist_all[hk].append(res); hist_all[ak].append(-res); hist_home[hk].append(res); hist_away[ak].append(-res)       # away history stored from the away team's view
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(eh - ea + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] = eh + k_ * (s - e); elo[ak] = ea - k_ * (s - e)
X = pd.DataFrame(rows, columns=["date", "res", "form_diff", "home_home_res", "away_away_res", "exp_gd", "gap"]).dropna()
tr, te = X[X.date < "2023-07-01"], X[X.date >= "2023-07-01"]; print("train", len(tr), "test", len(te))
names = {"form_diff": "recent form beyond rating (home minus away, last 8)", "home_home_res": "home team's HOME performance beyond rating (last 10 home)", "away_away_res": "away team's ROAD performance beyond rating (last 10 away)"}
for f, nm in names.items():
    for lab, S in (("train", tr), ("test", te)):
        A = np.c_[np.ones(len(S)), S[f]]; b, *_ = np.linalg.lstsq(A, S.res, rcond=None); r_ = S.res - A @ b; se = math.sqrt(r_.var() / ((S[f] - S[f].mean()) ** 2).sum())
        print(f"{nm:62s} {lab:5s} coef {b[1]:+.3f} (t={b[1]/se:+.1f})")
A = np.c_[np.ones(len(tr)), tr[["form_diff", "home_home_res", "away_away_res"]]]; b, *_ = np.linalg.lstsq(A, tr.res, rcond=None)
At = np.c_[np.ones(len(te)), te[["form_diff", "home_home_res", "away_away_res"]]]
print("TEST RMSE of goal-diff prediction: Elo only %.4f  +his signals %.4f   (coefs %s)" % (math.sqrt((te.res ** 2).mean()), math.sqrt(((te.res - At @ b) ** 2).mean()), np.round(b[1:], 3)))
big = te[te.gap > 150]; Ab = np.c_[np.ones(len(big)), big[["form_diff", "home_home_res", "away_away_res"]]]
print("   same, only games with a big rating gap (>150): Elo only %.4f  +signals %.4f  n=%d" % (math.sqrt((big.res ** 2).mean()), math.sqrt(((big.res - Ab @ b) ** 2).mean()), len(big)))
