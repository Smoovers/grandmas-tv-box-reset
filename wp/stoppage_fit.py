"""Stoppage-time fix: the live model clamped the clock at 90 and F[89]=1.0, so at 90'+ it believed NO goals could come (P=1.00 calls at 1-1 90'; Freiburg scored in 96').
ESPN match events (8.4k finished games, 26 league-seasons): 7.3% of all goals come in 2nd-half stoppage, 3.1% in 1st-half stoppage; stoppage length is ~7 min now.
Fit on games before 2025-08-01, test on 2025-08-01+: H/D/A log loss at live states in stoppage, old time handling vs new. Writes wp/stoppage.json."""
import gzip, json, glob, re, math, numpy as np
from scipy.stats import poisson
CUT = "2025-08-01"
def parse(c):
    m = re.match(r"(\d+)'(?:\+(\d+)')?", c or ""); return (int(m.group(1)), int(m.group(2) or 0)) if m else None
G = []
for f in sorted(glob.glob("data/espn/*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r["status"] != "STATUS_FULL_TIME" or len(r["teams"]) != 2: continue
        tm = {t["id"]: t for t in r["teams"]}; home = next(t for t in r["teams"] if t["ha"] == "home"); away = next(t for t in r["teams"] if t["ha"] == "away")
        try: fh, fa = int(home["score"]), int(away["score"])
        except Exception: continue
        gl = []; er = None
        for e in r["events"]:
            p = parse(e["clk"])
            if e["t"] == "End Regular Time" and p: er = p[1]
            if e["goal"] and p and e["team"] in tm:
                side = tm[e["team"]]["ha"]
                if e["t"] == "Own Goal": side = "away" if side == "home" else "home"
                gl.append((p[0], p[1], side))
        h = sum(1 for g in gl if g[2] == "home"); a = len(gl) - h
        if (h, a) != (fh, fa) or er is None: continue
        G.append(dict(date=r["date"][:10], fh=fh, fa=fa, goals=sorted(gl), S=er))
print("usable games", len(G), "of ~8.4k")
tr = [g for g in G if g["date"] < CUT]; te = [g for g in G if g["date"] >= CUT]; print("train", len(tr), "test", len(te))
# shape: share of goals by regular minute 1..90 (1H stoppage folded into 45), q = 2H stoppage share
cnt = np.zeros(90); st2 = 0; tot = 0
for g in tr:
    for m, a, s in g["goals"]:
        tot += 1
        if m == 90 and a > 0: st2 += 1
        elif m <= 45: cnt[max(m, 1) - 1] += 1
        elif m <= 90: cnt[m - 1] += 1
q = st2 / tot; sh = cnt / tot
# light smoothing of the regular-minute shape (3-min window)
k = np.convolve(sh, np.ones(5) / 5, mode="same"); k[:2] = sh[:2]; k[-2:] = sh[-2:]; k = k * (sh.sum() / k.sum())
cum = np.cumsum(k)                                           # cum share through minute m (index m-1); cum[89]+q = 1
S = np.array([g["S"] for g in tr]); ES = S.mean(); maxS = int(S.max())
pmf = np.bincount(S, minlength=maxS + 1) / len(S)
def rem_new(m):                                              # share of the match's goals still to come with m minutes completed
    if m <= 0: return 1.0
    if m < 90: return 1 - cum[m - 1]
    s = m - 90; return q * float(sum(pmf[j] * max(j - s, 0) for j in range(len(pmf)))) / ES
Fold = json.load(open("wp/soccer_model.json"))["F"]
def rem_old(m):
    m = int(min(max(m, 0), 90)); return 1.0 if m <= 0 else 1 - Fold[m - 1]
print(f"q (2H stoppage goal share) {q:.4f}, mean stoppage {ES:.2f} min; remaining goal share  min 80: old {rem_old(80):.3f} new {rem_new(80):.3f} | 89: old {rem_old(89):.3f} new {rem_new(89):.3f} | 90: old {rem_old(90):.3f} new {rem_new(90):.3f} | 93: old {rem_old(93):.3f} new {rem_new(93):.3f} | 45: old {rem_old(45):.3f} new {rem_new(45):.3f}")
json.dump(dict(q=q, ES=ES, cum=[round(x, 5) for x in cum], pmf=[round(x, 5) for x in pmf], fit_games=len(tr)), open("wp/stoppage.json", "w"))
# test: league-average rates only, so only the TIME handling differs
l1 = np.mean([g["fh"] for g in tr]); l2 = np.mean([g["fa"] for g in tr]); kk = np.arange(13)
def hda(rem, g1, g2):
    M2 = np.outer(poisson.pmf(kk, l1 * rem), poisson.pmf(kk, l2 * rem)); d = (g1 - g2) + kk[:, None] - kk[None, :]
    return np.array([M2[d > 0].sum(), M2[d == 0].sum(), M2[d < 0].sum()]) / M2.sum()
def score_at(g, m, s):
    h = sum(1 for x in g["goals"] if x[2] == "home" and (x[0], x[1]) <= (m, s)); a = sum(1 for x in g["goals"] if x[2] == "away" and (x[0], x[1]) <= (m, s)); return h, a
def ev(rows, name):
    res = {}
    for lab, fn in (("old", rem_old), ("new", rem_new)):
        L = []
        for g, m, s in rows:
            h, a = score_at(g, 90 if m >= 90 else m, s); p = hda(fn(m + s if m >= 90 else m), h, a)
            y = 0 if g["fh"] > g["fa"] else (1 if g["fh"] == g["fa"] else 2); L.append(-math.log(max(p[y], 1e-4)))
        res[lab] = np.array(L)
    d = res["old"] - res["new"]; rng = np.random.default_rng(0); idx = np.arange(len(d)); gid = np.array([id(r[0]) for r in rows]); ug = np.unique(gid)
    bs = []
    for _ in range(300):
        pick = rng.choice(ug, len(ug)); bs.append(np.mean(np.concatenate([d[gid == u] for u in pick])))
    print(f"{name}: n={len(d)} logloss old {res['old'].mean():.4f} new {res['new'].mean():.4f} gain {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}")
rows_st = [(g, 90, s) for g in te for s in range(0, g["S"])]                       # every stoppage minute the game was actually still on
ev(rows_st, "2H stoppage minutes (90+0 .. end)"); ev([(g, 90, 0) for g in te], "at 90'+0")
ev([(g, 80, 0) for g in te], "at 80' (control, should be ~same)"); ev([(g, 89, 0) for g in te], "at 89'")
# calibration at 90'+0 when level/1-goal margin: P(no more goals) / P(level game stays level)
lv = [(g, 90, 0) for g in te if score_at(g, 90, 0)[0] == score_at(g, 90, 0)[1]]
stay = np.mean([1 if (g["fh"] == g["fa"]) else 0 for g, _, _ in lv]); po = np.mean([hda(rem_old(90), *score_at(g, 90, 0))[1] for g, _, _ in lv]); pn = np.mean([hda(rem_new(90), *score_at(g, 90, 0))[1] for g, _, _ in lv])
print(f"level at 90'+0 (n={len(lv)}): stays level {stay:.3f} | old model said {po:.3f} | new model says {pn:.3f}")
