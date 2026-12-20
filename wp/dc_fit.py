"""Dixon-Coles low-score correction on top of the Elo-Poisson model. Fit rho in time order, test out of time (1X2 log loss, draw calibration)."""
import json, math, numpy as np, pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize_scalar, minimize
M = json.load(open("wp/soccer_model.json")); a1, a2, c, H = M["a1"], M["a2"], M["c"], M["H"]
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv")); D["Date"] = pd.to_datetime(D["Date"], errors="coerce")
D = D.dropna(subset=["Date", "FTHG", "FTAG", "HomeTeam", "AwayTeam"]).sort_values("Date")
D = D[D.Div.isin({"E0", "SP1", "D1", "I1", "F1", "N1", "P1", "T1", "SC0", "B1", "G1"})]
elo = {}; rows = []
for r in D.itertuples():
    hk, ak = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam); eh, ea = elo.get(hk, 1450.0), elo.get(ak, 1450.0)
    if r.Date >= pd.Timestamp("2016-07-01"):
        d = (eh + H - ea) / 400; rows.append((r.Date, math.exp(a1 + c * d), math.exp(a2 - c * d), int(r.FTHG), int(r.FTAG)))
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(eh - ea + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] = eh + k_ * (s - e); elo[ak] = ea - k_ * (s - e)
R = np.array([(x[1], x[2], x[3], x[4]) for x in rows]); dates = np.array([np.datetime64(x[0].date()) for x in rows])
tr = dates < np.datetime64("2023-07-01"); te = ~tr; print("train", tr.sum(), "test", te.sum())
def tau(i, j, l1, l2, rho):
    t = np.ones_like(l1)
    t = np.where((i == 0) & (j == 0), 1 - l1 * l2 * rho, t); t = np.where((i == 0) & (j == 1), 1 + l1 * rho, t)
    t = np.where((i == 1) & (j == 0), 1 + l2 * rho, t); t = np.where((i == 1) & (j == 1), 1 - rho, t); return np.maximum(t, 1e-6)
def nll(rho_fn, X):
    l1, l2, g1, g2 = X.T; rho = rho_fn(l1, l2)
    return -(poisson.logpmf(g1, l1) + poisson.logpmf(g2, l2) + np.log(tau(g1, g2, l1, l2, rho))).sum() / len(X)
fit1 = minimize_scalar(lambda r: nll(lambda a, b: r, R[tr]), bounds=(-0.3, 0.1), method="bounded"); rho = fit1.x
print(f"global rho (train 2016-2023): {rho:+.3f}   scoreline nll  plain {nll(lambda a,b:0.0,R[te]):.4f}  DC {nll(lambda a,b:rho,R[te]):.4f}  (test)")
fit2 = minimize(lambda p: nll(lambda a, b: p[0] + p[1] * (a + b - 2.6), R[tr]), [rho, 0.0], method="Nelder-Mead"); p0, p1 = fit2.x
print(f"rho depends on expected goals: rho = {p0:+.3f} + {p1:+.3f}*(l1+l2-2.6)   test nll {nll(lambda a,b:p0+p1*(a+b-2.6),R[te]):.4f}")
def p1x2(X, rho_fn):
    l1, l2, g1, g2 = X.T; rr = rho_fn(l1, l2); k = np.arange(10); out = np.zeros((len(X), 3))
    for n in range(len(X)):
        P = np.outer(poisson.pmf(k, l1[n]), poisson.pmf(k, l2[n]))
        for (i, j) in ((0, 0), (0, 1), (1, 0), (1, 1)): P[i, j] *= tau(np.array([i]), np.array([j]), np.array([l1[n]]), np.array([l2[n]]), rr[n] if hasattr(rr, "__len__") else rr)[0]
        P /= P.sum(); out[n] = (P[np.tril_indices(10, -1)].sum(), np.trace(P), P[np.triu_indices(10, 1)].sum())
    return out
Xt = R[te]; res = np.where(Xt[:, 2] > Xt[:, 3], 0, np.where(Xt[:, 2] == Xt[:, 3], 1, 2))
for name, fn in (("plain Poisson", lambda a, b: np.zeros_like(a)), (f"DC rho={rho:+.3f}", lambda a, b: np.full_like(a, rho)), ("DC rho(l)", lambda a, b: p0 + p1 * (a + b - 2.6))):
    P = p1x2(Xt, fn); ll = -np.log(P[np.arange(len(P)), res]).mean(); print(f"{name:16s} test 1X2 log loss {ll:.4f}   avg draw prob {P[:,1].mean():.3%} vs actual draw rate {(res==1).mean():.3%}")
    if name.startswith("DC rho("):
        for lo, hi in ((0, 2.2), (2.2, 2.6), (2.6, 3.0), (3.0, 9)):
            m = (Xt[:, 0] + Xt[:, 1] >= lo) & (Xt[:, 0] + Xt[:, 1] < hi); print(f"    exp goals {lo}-{hi}: n={m.sum():5d} model draw {P[m,1].mean():.3%} actual {(res[m]==1).mean():.3%}")
    if name == "plain Poisson":
        for lo, hi in ((0, 2.2), (2.2, 2.6), (2.6, 3.0), (3.0, 9)):
            m = (Xt[:, 0] + Xt[:, 1] >= lo) & (Xt[:, 0] + Xt[:, 1] < hi); print(f"    exp goals {lo}-{hi}: n={m.sum():5d} model draw {P[m,1].mean():.3%} actual {(res[m]==1).mean():.3%}")
json.dump(dict(rho=round(float(rho), 4), r0=round(float(p0), 4), r1=round(float(p1), 4)), open("wp/dc_model.json", "w"))

# residual draw calibration: after DC, scale the draw probability by b (fit on train) and renormalise
Xtr = R[tr]; rtr = np.where(Xtr[:, 2] > Xtr[:, 3], 0, np.where(Xtr[:, 2] == Xtr[:, 3], 1, 2)); Ptr = p1x2(Xtr, lambda a, b: np.full_like(a, rho))
def ll_b(b, P, r): Q = P.copy(); Q[:, 1] *= b; Q /= Q.sum(1, keepdims=True); return -np.log(Q[np.arange(len(Q)), r]).mean()
b = minimize_scalar(lambda b: ll_b(b, Ptr, rtr), bounds=(0.8, 1.3), method="bounded").x
Pte = p1x2(Xt, lambda a, b_: np.full_like(a, rho)); print(f"draw boost b={b:.3f} (train)   TEST log loss DC {ll_b(1.0,Pte,res):.4f} -> DC+boost {ll_b(b,Pte,res):.4f}")
Q = Pte.copy(); Q[:, 1] *= b; Q /= Q.sum(1, keepdims=True); print(f"   avg draw prob after boost {Q[:,1].mean():.3%} vs actual {(res==1).mean():.3%}; avg home {Q[:,0].mean():.3%} vs {(res==0).mean():.3%}")
json.dump(dict(rho=round(float(rho), 4), r0=round(float(p0), 4), r1=round(float(p1), 4), draw_boost=round(float(b), 4)), open("wp/dc_model.json", "w"))
