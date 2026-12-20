"""Lineup knowledge: who normally starts for a team (last 6 matches) vs who starts today. Fit the effect on goals, test out of time."""
import gzip, json, glob, math, re, difflib, os
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
M = json.load(open(os.path.join(HERE, "soccer_model.json"))); a1, a2, c, H, elo = M["a1"], M["a2"], M["c"], M["H"], M["elo"]
SL = {"eng.1": "en.1", "esp.1": "es.1", "ger.1": "de.1", "ita.1": "it.1", "fra.1": "fr.1", "ned.1": "nl.1", "por.1": "pt.1", "tur.1": "tr.1", "sco.1": "sco.1", "bel.1": "be.1", "gre.1": "gr.1"}
norm = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("-", " ")).strip()
T = {}
for k in elo: lg, n = k.split("|", 1); T.setdefault(lg, {})[norm(n)] = k
def rating(lg, name):
    m = difflib.get_close_matches(norm(name), list(T.get(lg, {})), n=1, cutoff=0.6); return elo[T[lg][m[0]]] if m else None
games = {}
for f in glob.glob(os.path.join(ROOT, "data/espn/*.jsonl.gz")):
    slug = os.path.basename(f).split("_")[0]
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r["status"] == "STATUS_FULL_TIME" and r["id"] not in games: r["_slug"] = slug; games[r["id"]] = r
G = sorted(games.values(), key=lambda r: r["date"]); print("matches", len(G))
hist = {}          # team id -> list of (starter set, formation)
rows = []
def feats(tid, xi, form):
    h = hist.get(tid, [])[-6:]
    if len(h) < 4 or not xi: return None
    cnt = {}
    for s, _, _ in h:
        for p in s: cnt[p] = cnt.get(p, 0) + 1
    usual = {p for p, n in cnt.items() if n >= 0.6 * len(h)}
    miss = len(usual - xi); chg = len(xi - h[-1][0])
    hh = hist[tid][-15:]; tot = {}
    for _, _, gc in hh:
        for p, v in gc.items(): tot[p] = tot.get(p, 0) + (v or 0)
    T_ = sum(tot.values()) or 1; share = sum(v for p, v in tot.items() if p not in xi) / T_; fchg = int(bool(form) and bool(h[-1][1]) and form != h[-1][1])
    return share, chg, fchg
for r in G:
    tm = {t["ha"]: t for t in r["teams"]}
    if "home" not in tm or "away" not in tm: continue
    ro = {x["ha"]: x for x in r["rosters"]}
    if "home" not in ro or "away" not in ro: continue
    xi = {s: {p["id"] for p in ro[s]["players"] if p.get("st")} for s in ("home", "away")}
    fm = {s: ro[s].get("formation") for s in ("home", "away")}
    fh, fa = feats(tm["home"]["id"], xi["home"], fm["home"]), feats(tm["away"]["id"], xi["away"], fm["away"])
    lg = SL.get(r["_slug"]); rh, ra = rating(lg, tm["home"]["name"]), rating(lg, tm["away"]["name"])
    if fh and fa and rh is not None and ra is not None and len(xi["home"]) == 11 and len(xi["away"]) == 11:
        d = (rh + H - ra) / 400; rows.append((r["date"], math.exp(a1 + c * d), math.exp(a2 - c * d), int(tm["home"]["score"]), int(tm["away"]["score"]), fh, fa))
    for s in ("home", "away"):
        if len(xi[s]) == 11: hist.setdefault(tm[s]["id"], []).append((xi[s], fm[s], {p["id"]: (p.get("stats") or {}).get("totalGoals", 0) + (p.get("stats") or {}).get("goalAssists", 0) for p in ro[s]["players"]}))
print("usable rows", len(rows))
cut = "2025-08-01"; tr = [x for x in rows if x[0] < cut]; te = [x for x in rows if x[0] >= cut]; print("train", len(tr), "test", len(te))
def design(X):
    L1 = np.array([x[1] for x in X]); L2 = np.array([x[2] for x in X]); g1 = np.array([x[3] for x in X]); g2 = np.array([x[4] for x in X])
    fh = np.array([x[5] for x in X], float); fa = np.array([x[6] for x in X], float)       # cols: miss, chg, fchg
    return L1, L2, g1, g2, fh, fa
def lam(theta, D):
    L1, L2, g1, g2, fh, fa = D; b_om, b_oc, b_dm, b_df = theta   # own missing->attack, own changes->attack, opp missing->conceding, formation change
    e1 = np.exp(-b_om * fh[:, 0] - b_oc * fh[:, 1] + b_dm * fa[:, 0] - b_df * fh[:, 2] * 0)
    e2 = np.exp(-b_om * fa[:, 0] - b_oc * fa[:, 1] + b_dm * fh[:, 0])
    return L1 * e1, L2 * e2
def nll(theta, D):
    l1, l2 = lam(theta, D); g1, g2 = D[2], D[3]
    return -(poisson.logpmf(g1, l1) + poisson.logpmf(g2, l2)).sum() + 40 * np.sum(np.square(theta))     # light ridge
Dtr, Dte = design(tr), design(te)
th = minimize(nll, np.zeros(4), args=(Dtr,), method="Nelder-Mead", options=dict(maxiter=2000)).x
print("theta [own_miss->attack, own_changes->attack, opp_miss->concede, (unused)]:", np.round(th, 4))
def ll1x2(D, theta):
    l1, l2 = lam(theta, D); g1, g2 = D[2], D[3]; k = np.arange(11); s = 0
    for a, b, x, y in zip(l1, l2, g1, g2):
        P = np.outer(poisson.pmf(k, a), poisson.pmf(k, b)); p = (P[np.tril_indices(11, -1)].sum(), np.trace(P), P[np.triu_indices(11, 1)].sum()); o = 0 if x > y else 1 if x == y else 2; s += -math.log(max(p[o], 1e-9))
    return s / len(g1)
base = ll1x2(Dte, np.zeros(4)); new = ll1x2(Dte, th); print(f"TEST log loss  Elo only {base:.4f}  +lineup {new:.4f}  gain {base-new:+.4f}")
# bootstrap the gain
rng = np.random.default_rng(0); idx = np.arange(len(te)); gains = []
l_b = ll1x2(Dte, np.zeros(4)); 
def per_game(D, theta):
    l1, l2 = lam(theta, D); g1, g2 = D[2], D[3]; k = np.arange(11); out = []
    for a, b, x, y in zip(l1, l2, g1, g2):
        P = np.outer(poisson.pmf(k, a), poisson.pmf(k, b)); p = (P[np.tril_indices(11, -1)].sum(), np.trace(P), P[np.triu_indices(11, 1)].sum()); o = 0 if x > y else 1 if x == y else 2; out.append(-math.log(max(p[o], 1e-9)))
    return np.array(out)
d = per_game(Dte, np.zeros(4)) - per_game(Dte, th)
for _ in range(1000): gains.append(d[rng.integers(0, len(d), len(d))].mean())
print("gain 90% CI", np.round(np.percentile(gains, [5, 95]), 4))
# refit on everything for live use
thf = minimize(nll, th, args=(design(rows),), method="Nelder-Mead", options=dict(maxiter=2000)).x
print("final theta", np.round(thf, 4))
json.dump(dict(own_miss=round(float(thf[0]), 4), own_chg=round(float(thf[1]), 4), opp_miss=round(float(thf[2]), 4), n=len(rows), test_gain=round(float(base - new), 4), gain_ci=[round(float(x), 4) for x in np.percentile(gains, [5, 95])]), open(os.path.join(HERE, "lineup_model2.json"), "w"), indent=1)
