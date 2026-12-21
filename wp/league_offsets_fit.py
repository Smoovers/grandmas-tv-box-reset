"""Fit cross-league strength offsets from this season's UEFA club games (data/uefa_raw.json). Ridge toward a UEFA-ranking-style prior."""
import json, math, re
import numpy as np
from scipy.optimize import minimize
src = open("wp/refresh_ratings.py").read().split("D = pd.read_csv")[0]; exec(src)       # norm, ALIAS, key_for, elo, H, keys
LG = ["en.1", "es.1", "de.1", "it.1", "fr.1", "pt.1", "nl.1", "be.1", "tr.1", "gr.1", "sco.1"]
PRIOR = {"en.1": 0, "es.1": -15, "de.1": -40, "it.1": -40, "fr.1": -75, "pt.1": -110, "nl.1": -110, "be.1": -140, "tr.1": -170, "gr.1": -170, "sco.1": -180}
def find(name):
    best = None
    for sl in LG:
        k, c = key_for(sl, name, False)
        if k and c >= 0.9 and (best is None or c > best[2]): best = (sl, k, c)
    return best
rows = json.load(open("data/uefa_raw.json")); X = []; teams = {}
for d, comp, stage, h, a, g1, g2, eps in rows:
    if eps not in ("FT", "AET", "AP") or g1 is None or "Qualif" in (stage or "") and False: continue
    fh, fa = find(h), find(a)
    if fh and fa and fh[0] != fa[0]:
        gd = int(g1) - int(g2); X.append((LG.index(fh[0]), LG.index(fa[0]), elo[fh[1]], elo[fa[1]], 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0)); teams[h] = fh[0]; teams[a] = fa[0]
print("cross-league games used:", len(X), "teams matched:", len(teams))
X = np.array(X); P = np.array([PRIOR[l] for l in LG], float); LAM = 1 / (2 * 60.0 ** 2)
def nll(o):
    z = (elo_h := X[:, 2]) + o[X[:, 0].astype(int)] - X[:, 3] - o[X[:, 1].astype(int)] + H
    e = 1 / (1 + 10 ** (-z / 400)); e = np.clip(e, 1e-6, 1 - 1e-6)
    return -(X[:, 4] * np.log(e) + (1 - X[:, 4]) * np.log(1 - e)).sum() + LAM * ((o - P) ** 2).sum()
r = minimize(nll, P, method="L-BFGS-B"); o = r.x - r.x[0]
b0 = nll(np.zeros(len(LG))); print("nll zero-offsets", round(b0, 1), "prior", round(nll(P), 1), "fit", round(r.fun, 1))
res = {l: round(float(v)) for l, v in zip(LG, o)}; print(res)
M = json.load(open("wp/soccer_model.json")); M["league_offset"] = res; json.dump(M, open("wp/soccer_model.json", "w"))
json.dump({"offsets": res, "prior": PRIOR, "n": len(X)}, open("wp/league_offsets.json", "w"))
