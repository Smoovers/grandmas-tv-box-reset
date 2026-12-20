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
        rows.append((pen["home"] - pen["away"], op["home"] - op["away"], resid, (pen["home"] + pen["away"]) > 0))
X = np.array(rows, float); print("11v11 games:", len(X), " with a penalty goal before 41':", int(X[:, 3].sum()))
# regress rest-of-match goal diff residual on penalty diff and open-play diff so far
A = np.c_[np.ones(len(X)), X[:, 0], X[:, 1]]; y = X[:, 2]; b, *_ = np.linalg.lstsq(A, y, rcond=None)
res = y - A @ b; cov = np.linalg.inv(A.T @ A) * res.var(); se = np.sqrt(np.diag(cov))
print(f"rest-of-match goal-diff residual ~ {b[0]:+.3f} + {b[1]:+.3f} x (penalty goals home-away)  [se {se[1]:.3f}]  + {b[2]:+.3f} x (open-play goals home-away) [se {se[2]:.3f}]")
print("=> a penalty goal is worth", f"{b[1]:+.3f}", "goals of future momentum vs", f"{b[2]:+.3f}", "for an open-play goal (negative = the leader later does worse than the score suggests)")
# the exact situation: level at 41' (home pens - away pens != 0 ... equal total goals) and exactly one side's goals include a penalty
sit = X[(np.abs(X[:, 0]) == 1) & (X[:, 0] + X[:, 1] == 0)]    # penalty margin +-1 and total goal diff 0 -> level, one side got there by penalty... (pen diff + open diff = 0)
print(f"level at 41' where one side's goal was a penalty and the other's open play: n={len(sit)}; avg rest-of-match goal diff for the PENALTY-scoring side vs Elo expectation: {-np.mean(sit[:,0]*sit[:,2]):+.3f} goals (negative = open-play scorer outperforms)")
sc = -np.sign(sit[:, 0]) * sit[:, 2]; print("   open-play side outperforms Elo by", f"{np.mean(sc):+.3f}", "+/-", f"{1.96*np.std(sc)/math.sqrt(len(sc)):.3f}", "goals over the rest of the match")
