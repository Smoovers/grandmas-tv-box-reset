"""NHL cycle 34 learn-the-game: who scores next (momentum / score effects), goal clustering, first-goal value, Poisson check.
Usage: nhl_next_learn.py data/nhl_goals.json.gz   (3,224 reg-season games 2024-25..2026-27; SO excluded; goal tuple = period,ptype,sec,hs,as,strength,mod,team)
GUESSES written BEFORE running (2026-12-23 cycle 34):
 1. After a (non-EN) goal, the NEXT non-EN goal is by the same team 50-52% (no momentum; small strength confound).
 2. Score effects: after a goal that leaves a 1-goal game, the TRAILING team scores the next goal ~51-53%.
 3. Scoring first wins ~68% (home first ~72%, away first ~64%).
 4. First goal in the first 5 min -> team wins ~58%; first goal after 40:00 -> ~78%.
 5. P(another goal within 120s of a goal) is within 15% of the plain Poisson rate (no real clustering).
 6. Total regulation goals variance/mean ~1.05-1.15 (near Poisson); P(0-0 after 20 min) ~12%.
 Baseline to beat for "who was more correct": plain Poisson / 50-50 coin on next scorer.
"""
import sys, json, gzip, math, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
R = {k: v for k, v in json.load(gzip.open(sys.argv[1])).items() if v}
rng = np.random.default_rng(7)
def boot(vals_by_game, f, B=2000):
    arr = [vals_by_game[k] for k in vals_by_game if len(vals_by_game[k])]
    est = f(np.concatenate(arr)); out = []
    for _ in range(B):
        idx = rng.integers(0, len(arr), len(arr)); out.append(f(np.concatenate([arr[i] for i in idx])))
    return est, np.percentile(out, [2.5, 97.5])
def fmt(e, c, pct=True): return f"{e*100:.1f}% (CI {c[0]*100:.1f}..{c[1]*100:.1f})" if pct else f"{e:.4f} (CI {c[0]:.4f}..{c[1]:.4f})"
ev = {}
for g, v in R.items():
    gl = [x for x in v["goals"] if x[1] != "SO"]
    ph = pa = 0; out = []
    for pn, pt, s, hs, a, st, mod, tm in gl:
        side = 1 if hs > ph else -1
        out.append(dict(t=(pn-1)*1200+s if pt == "REG" else 3600+s, pt=pt, side=side, en=(mod == "empty-net"), post=hs-a))
        ph, pa = hs, a
    ev[g] = (out, v)
same = {}; trail = {}; rows = []
for g, (gl, v) in ev.items():
    gl = [x for x in gl if x["pt"] == "REG"]
    s1, s2 = [], []
    for i in range(len(gl)-1):
        a, b = gl[i], gl[i+1]
        if a["en"] or b["en"]: continue
        s1.append(1.0 if a["side"] == b["side"] else 0.0)
        if abs(a["post"]) == 1: s2.append(1.0 if b["side"] != a["side"] else 0.0)
        rows.append((g, v["season"], int(b["side"] == 1), a["post"], a["side"]))
    same[g] = np.array(s1); trail[g] = np.array(s2)
e, c = boot(same, np.mean); print("[1] next goal same team as last goal:", fmt(e, c), " n=", sum(len(x) for x in same.values()))
e, c = boot(trail, np.mean); print("[2] 1-goal game after goal: trailer scores next (ties it):", fmt(e, c), " n=", sum(len(x) for x in trail.values()))
df = pd.DataFrame(rows, columns=["g", "season", "y", "post", "last"])
tr, te = df[df.season == 2025], df[df.season >= 2026]
def feats(d, k):
    cols = [np.zeros(len(d))]
    if k >= 1: cols.append(np.clip(d.post, -3, 3).values)
    if k >= 2: cols.append(d["last"].values)
    return np.column_stack(cols)
def ll(p, y): p = np.clip(p, 1e-6, 1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
lls = {}
for k in (0, 1, 2):
    m = LogisticRegression(C=1e6).fit(feats(tr, k), tr.y); p = m.predict_proba(feats(te, k))[:, 1]
    lls[k] = ll(p, te.y.values); print(f"[2b] OOT next-scorer-is-home k={k} logloss {lls[k].mean():.5f} coef {np.round(m.coef_, 3)} n_test={len(te)}")
for k in (1, 2):
    gain = lls[0]-lls[k]; d = {g: gain[(te.g.values == g)] for g in te.g.unique()}
    e, c = boot(d, np.mean); print(f"   gain of k={k} over home-only:", fmt(e, c, False))
fg = {}; early = {}; late = {}; hf = {}; af = {}
for g, (gl, v) in ev.items():
    if not gl: continue
    f = gl[0]; hw = v["hs"] > v["as_"]
    w = 1.0 if (f["side"] == 1) == hw else 0.0
    fg[g] = np.array([w]); (hf if f["side"] == 1 else af)[g] = np.array([w])
    if f["t"] <= 300: early[g] = np.array([w])
    if f["t"] >= 2400: late[g] = np.array([w])
for nm, d in (("scoring first wins", fg), ("home scores first wins", hf), ("away scores first wins", af), ("first goal <=5:00 wins", early), ("first goal >=40:00 wins", late)):
    e, c = boot(d, np.mean); print("[3/4]", nm, fmt(e, c), "n=", len(d))
nev = hit = 0; mins = 0
for g, (gl, v) in ev.items():
    gl = [x for x in gl if x["pt"] == "REG"]; mins += 60
    for i, a in enumerate(gl):
        if a["en"]: continue
        nev += 1
        if i+1 < len(gl) and gl[i+1]["t"] - a["t"] <= 120 and not gl[i+1]["en"]: hit += 1
rate = nev / mins
print(f"[5] P(next goal within 120s | goal) = {hit/nev*100:.1f}% ; Poisson rate {rate:.4f}/min -> {(1-math.exp(-rate*2))*100:.1f}% ; ratio {hit/nev/(1-math.exp(-rate*2)):.2f}")
byt = {}
for g, (gl, v) in ev.items():
    gg = [x for x in v["goals"] if x[1] == "REG"]; gl = [x for x in gl if x["pt"] == "REG"]
    for i in range(len(gg)-1):
        if gl[i]["en"] or gl[i+1]["en"]: continue
        byt.setdefault(gg[i][5], []).append(gl[i+1]["t"] - gl[i]["t"] <= 120)
for k, x in byt.items(): print(f"    after {k} goal: next within 120s {np.mean(x)*100:.1f}% n={len(x)}")
tg = np.array([sum(1 for x in gl if x["pt"] == "REG") for gl, v in ev.values()])
print(f"[6] reg goals mean {tg.mean():.3f} var {tg.var():.3f} var/mean {tg.var()/tg.mean():.3f}")
pois = np.array([math.exp(-tg.mean())*tg.mean()**k/math.factorial(k) for k in range(15)]); emp = np.bincount(np.minimum(tg, 14), minlength=15)/len(tg)
print("    emp %:", np.round(emp[:13]*100, 1)); print("    poi %:", np.round(pois[:13]*100, 1))
p1 = np.array([sum(1 for x in gl if x["pt"] == "REG" and x["t"] < 1200) for gl, v in ev.values()])
print(f"    0-0 after P1 {np.mean(p1==0)*100:.1f}%; Poisson on P1 mean {p1.mean():.3f}: {math.exp(-p1.mean())*100:.1f}%; P1 var/mean {p1.var()/p1.mean():.3f}")
# [7] OOT: is the total-goal count under-dispersed vs Poisson? train 2024-25, test 2025-26+. Compare Poisson(mean) vs smoothed train histogram.
seas = np.array([v["season"] for gl, v in ev.values()]); trm = seas == 2025
mu = tg[trm].mean(); h = np.bincount(np.minimum(tg[trm], 14), minlength=15) + 0.5; h = h/h.sum()
po = np.array([math.exp(-mu)*mu**k/math.factorial(k) for k in range(15)]); po[14] += 1-po.sum()
te_t = np.minimum(tg[~trm], 14); gain = np.log(h[te_t]) - np.log(po[te_t])
e, c = boot({i: np.array([x]) for i, x in enumerate(gain)}, np.mean)
print(f"[7] OOT total-goal log-lik per game: histogram minus Poisson = {e:.4f} (CI {c[0]:.4f}..{c[1]:.4f}), n_test={len(te_t)}; train var/mean {tg[trm].var()/mu:.3f} test {tg[~trm].var()/tg[~trm].mean():.3f}")
for L in (5.5, 6.5):
    k = int(L+0.5); print(f"    P(reg total >= {k}): test actual {np.mean(tg[~trm]>=k)*100:.1f}% | train Poisson {po[k:].sum()*100:.1f}% | train hist {h[k:].sum()*100:.1f}%")
