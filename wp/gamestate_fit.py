"""Do goals from penalties overstate who is the better team? At minute 41, regress the REST-of-match goal difference (minus what Elo expects) on
(penalty goals home - penalty goals away so far) and the open-play goal difference so far."""
import gzip, json, glob, math, re, difflib, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
M = json.load(open(os.path.join(HERE, "soccer_model.json"))); a1, a2, c, H, F, elo = M["a1"], M["a2"], M["c"], M["H"], M["F"], M["elo"]
SL = {"eng.1": "en.1", "esp.1": "es.1", "ger.1": "de.1", "ita.1": "it.1", "fra.1": "fr.1", "ned.1": "nl.1", "por.1": "pt.1", "tur.1": "tr.1", "sco.1": "sco.1", "bel.1": "be.1", "gre.1": "gr.1"}
norm = lambda s: re.sub(r"[^a-z ]", "", s.lower().replace("-", " ")).strip()
T = {}
for k in elo: lg, n = k.split("|", 1); T.setdefault(lg, {})[norm(n)] = k
def rating(lg, name):
    m = difflib.get_close_matches(norm(name), list(T.get(lg, {})), n=1, cutoff=0.6); return elo[T[lg][m[0]]] if m else None
def minute(clk):
    m = re.match(r"(\d+)'(?:\+(\d+))?", clk or ""); return None if not m else int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0)
CUT = 41; rows = []; seen = set()
for f in glob.glob(os.path.join(ROOT, "data/espn/*.jsonl.gz")):
    lg = SL.get(os.path.basename(f).split("_")[0])
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r["id"] in seen or r["status"] != "STATUS_FULL_TIME": continue
        seen.add(r["id"]); tm = {t["ha"]: t for t in r["teams"]}
        if "home" not in tm: continue
        rh, ra = rating(lg, tm["home"]["name"]), rating(lg, tm["away"]["name"])
        if rh is None or ra is None: continue
        d = (rh + H - ra) / 400; l1, l2 = math.exp(a1 + c * d), math.exp(a2 - c * d); rem = 1 - F[CUT - 1]
        pen = {"home": 0, "away": 0}; op = {"home": 0, "away": 0}; after = {"home": 0, "away": 0}; sendoff = False
        for e in r["events"]:
            mm = minute(e["clk"]); s = "home" if e["team"] == tm["home"]["id"] else "away" if e["team"] == tm["away"]["id"] else None
            if mm is None or s is None: continue
            if "Red" in e["t"] and mm <= 90: sendoff = True
            if not e.get("goal"): continue
            if mm <= CUT: (pen if "Penalty" in e["t"] else op)[s] += 1
            else: after[s] += 1
        if sendoff: continue                                    # keep it 11 v 11
        exp = (l1 - l2) * rem; resid = (after["home"] - after["away"]) - exp
        rows.append((r["date"], l1, l2, pen["home"] + op["home"], pen["away"] + op["away"], pen["home"] + op["home"] + after["home"], pen["away"] + op["away"] + after["away"]))

from scipy.stats import poisson
rows.sort(); n = len(rows); cut = int(n * 0.55); print("games", n, "train", cut, "test", n - cut)
k = np.arange(12); rem = 1 - F[CUT - 1]
def ll(sub, g):
    tot = 0
    for _, l1, l2, h, a, fh, fa in sub:
        lead = h - a; L1, L2 = l1 * rem * math.exp(-g * lead), l2 * rem * math.exp(g * lead)
        P = np.outer(poisson.pmf(k, L1), poisson.pmf(k, L2)); d = (h - a) + k[:, None] - k[None, :]
        p = (P[d > 0].sum(), P[d == 0].sum(), P[d < 0].sum()); o = 0 if fh > fa else 1 if fh == fa else 2; tot += -math.log(max(p[o] / sum(p), 1e-9))
    return tot / len(sub)
best = min(((ll(rows[:cut], g), g) for g in (0, 0.03, 0.05, 0.07, 0.1, 0.13, 0.17)))
print("best g on train:", best[1], " train ll", round(best[0], 4))
print("TEST log loss at minute 41, g=0:", round(ll(rows[cut:], 0), 4), " g=%.2f:" % best[1], round(ll(rows[cut:], best[1]), 4))
