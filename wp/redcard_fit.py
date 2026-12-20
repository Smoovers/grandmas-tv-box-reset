"""Fit what a red card does to scoring: goals-after-red vs the goals the Elo model expected for the rest of that match.
Writes wp/redcard_model.json: m_for (red-card team's scoring multiplier), m_opp (opponent's), by 10v11 / 9v11."""
import gzip, json, glob, math, re, difflib, os, sys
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
rows = []; seen = set()
for f in glob.glob(os.path.join(ROOT, "data/espn/*.jsonl.gz")):
    slug = os.path.basename(f).split("_")[0]; lg = SL.get(slug)
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r["id"] in seen or r["status"] != "STATUS_FULL_TIME": continue
        seen.add(r["id"]); tm = {t["ha"]: t for t in r["teams"]}
        if "home" not in tm: continue
        rh, ra = rating(lg, tm["home"]["name"]), rating(lg, tm["away"]["name"])
        if rh is None or ra is None: continue
        d = (rh + H - ra) / 400; l1, l2 = math.exp(a1 + c * d), math.exp(a2 - c * d)
        reds = [(minute(e["clk"]), e["team"]) for e in r["events"] if e["t"] in ("Red Card",) or "Red" in e["t"]]
        reds = [(m, t) for m, t in reds if m is not None and m < 88]
        if len(reds) != 1: continue                                  # clean single-red games only
        m0, tid = reds[0]; side = "home" if tm["home"]["id"] == tid else "away"
        rem = (1 - F[min(m0, 90) - 1]) if m0 >= 1 else 1.0
        g = {"home": 0, "away": 0}; gb = {"home": 0, "away": 0}
        for e in r["events"]:
            if not e.get("goal"): continue
            mm = minute(e["clk"]); s = "home" if e["team"] == tm["home"]["id"] else "away" if e["team"] == tm["away"]["id"] else None
            if s is None or mm is None: continue
            (g if mm > m0 else gb)[s] += 1
        exp = {"home": l1 * rem, "away": l2 * rem}; opp = "away" if side == "home" else "home"
        rows.append((m0, g[side], exp[side], g[opp], exp[opp], gb[side], gb[opp], l1 if side == "home" else l2, l2 if side == "home" else l1, r["id"]))
R = np.array([x[:9] for x in rows], float); print("single-red games:", len(R))
out = {}
for name, sel in (("all", R[:, 0] >= 0), ("early(<45)", R[:, 0] < 45), ("mid(45-70)", (R[:, 0] >= 45) & (R[:, 0] < 70)), ("late(70+)", R[:, 0] >= 70)):
    S = R[sel]; mf = S[:, 1].sum() / S[:, 2].sum(); mo = S[:, 3].sum() / S[:, 4].sum()
    # bootstrap CI
    rng = np.random.default_rng(1); bf = []; bo = []
    for _ in range(2000):
        i = rng.integers(0, len(S), len(S)); bf.append(S[i, 1].sum() / S[i, 2].sum()); bo.append(S[i, 3].sum() / S[i, 4].sum())
    print(f"{name:11s} n={len(S):4d}  red team goals x{mf:.2f} [{np.percentile(bf,5):.2f},{np.percentile(bf,95):.2f}]   opponent goals x{mo:.2f} [{np.percentile(bo,5):.2f},{np.percentile(bo,95):.2f}]")
    out[name] = dict(n=int(len(S)), m_for=round(mf, 3), m_opp=round(mo, 3))
# pre-red check: is the red-card team just weaker / already behind? (goals before the red vs expected)
print("pre-red goals red team / opp:", R[:, 0].size, "see log")
json.dump(dict(m_for=out["all"]["m_for"], m_opp=out["all"]["m_opp"], detail=out, n=out["all"]["n"]), open(os.path.join(HERE, "redcard_model.json"), "w"), indent=1)
