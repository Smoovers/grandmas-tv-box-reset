"""NHL cycle 53 learn-the-game: total-goal dispersion, PP/EN shares, score-after-2 win rate vs Poisson, 1-goal games.
Usage: nhl_learn14.py data/nhl_goals.json.gz  (REG season only; train 2024-25, test 2025-26+; bootstrap over games)
GUESSES written BEFORE running (2026-12-24 cycle 53):
 G1 Regulation total goals var/mean 1.00-1.15 (near Poisson; CI includes 1.0).
 G2 PP goals 20-24% of all goals; SH 2-3%; EN goals 5-7% of goals; PP share same train vs test within 1.5 pts.
 G3 Team leading by 1 after 2 periods wins 73-79%; by 2 wins 90-95%; an independent-Poisson P3 (league P3 rate) is within 3 pts.
 G4 Games ending 1-goal margin (incl EN): 50-56%; Poisson baseline says within 3 pts.
 G5 P(0-0 after P1) 14-20%, Poisson (league P1 rate) within 2 pts.
 G6 Home mean goals - away mean 0.10-0.25, same in train and test within 0.1.
Market: none in repo -> baseline = independent Poisson with league-wide period rates.
"""
import sys, json, gzip, numpy as np
rng = np.random.default_rng(3)
R = json.load(gzip.open(sys.argv[1]))
G = []
for g, v in R.items():
    if not v: continue
    gs = [x for x in v["goals"] if x[1] == "REG"]
    G.append(dict(season=v["season"], last=v["last"], goals=gs, hs=v["hs"], as_=v["as_"]))
tr = lambda r: r["season"] <= 2025
def bm(x, B=1500):
    x = np.asarray(x, float); n = len(x); b = [x[rng.integers(0, n, n)].mean() for _ in range(B)]
    return x.mean(), np.percentile(b, [2.5, 97.5])
def reg(r):  # regulation score (periods 1-3)
    h = sum(1 for x in r["goals"] if x[3] > 0 and False)
    return None
# regulation goals by side: goal rows carry running score after goal at idx 3,4 (home,away)
def score_at(r, per):
    s = (0, 0)
    for x in sorted(r["goals"], key=lambda z: (z[0], z[2])):
        if x[0] <= per: s = (x[3], x[4])
    return s
for r in G:
    r["reg"] = score_at(r, 3); r["p2"] = score_at(r, 2); r["p1"] = score_at(r, 1)
print("games", len(G), "train", sum(tr(r) for r in G))
print("\n[G1] total regulation goals")
for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
    t = np.array([sum(r["reg"]) for r in G if sel(r)], float)
    v = lambda a: a.var(ddof=1) / a.mean()
    bs = [v(t[rng.integers(0, len(t), len(t))]) for _ in range(1500)]
    print(f" {nm}: n={len(t)} mean {t.mean():.3f} var/mean {v(t):.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]")
print("\n[G2] goal type shares")
for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
    tot = sum(len(r["goals"]) for r in G if sel(r))
    pp = sum(1 for r in G if sel(r) for x in r["goals"] if x[5] == "pp"); sh = sum(1 for r in G if sel(r) for x in r["goals"] if x[5] == "sh")
    en = sum(1 for r in G if sel(r) for x in r["goals"] if "empty" in str(x[6]))
    print(f" {nm}: goals {tot} PP {pp/tot:.3f} SH {sh/tot:.3f} EN {en/tot:.3f}")
print("\n[G3] lead after 2 periods vs independent Poisson P3")
P3 = np.mean([sum(1 for x in r["goals"] if x[0] == 3) for r in G])
p3h = np.mean([r["reg"][0] - r["p2"][0] for r in G]); p3a = np.mean([r["reg"][1] - r["p2"][1] for r in G])
print(f" league P3 goals home {p3h:.3f} away {p3a:.3f}")
N = 300000
for lead in (1, 2):
    for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
        w = []
        for r in G:
            if not sel(r): continue
            d = r["p2"][0] - r["p2"][1]
            if abs(d) == lead:
                lead_home = d > 0
                w.append(int((r["hs"] > r["as_"]) == lead_home))
        m, ci = bm(w)
        print(f" lead {lead} after P2 {nm}: n={len(w)} leader wins {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
    # Poisson baseline: leader P3 goals ~ Pois(rate_l), trailer ~ Pois(rate_t); rates by side avg (leader tends to be better; use avg rate)
    rl = (p3h + p3a) / 2
    a = rng.poisson(rl, N); b = rng.poisson(rl, N); fin = lead + a - b
    pw = (fin > 0).mean() + 0.5 * (fin == 0).mean()  # OT coin flip
    print(f"  Poisson baseline (avg P3 rate {rl:.3f}, tie=coin flip): leader wins {pw:.3f}")
print("\n[G4] 1-goal games (final, incl OT/SO and EN)")
for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
    x = [int(abs(r["hs"] - r["as_"]) == 1) for r in G if sel(r)]; m, ci = bm(x)
    print(f" {nm}: n={len(x)} one-goal {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
H = np.mean([r["reg"][0] for r in G]); A = np.mean([r["reg"][1] for r in G])
a = rng.poisson(H, 500000); b = rng.poisson(A, 500000); d = np.abs(a - b)
print(f" Poisson baseline on regulation goals (H {H:.2f} A {A:.2f}): regulation margin 1 {(d==1).mean():.3f}, tied {(d==0).mean():.3f}; actual regulation tied {np.mean([r['reg'][0]==r['reg'][1] for r in G]):.3f}, reg margin1 {np.mean([abs(r['reg'][0]-r['reg'][1])==1 for r in G]):.3f}")
print("\n[G5] 0-0 after P1")
for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
    x = [int(r["p1"] == (0, 0)) for r in G if sel(r)]; m, ci = bm(x)
    print(f" {nm}: n={len(x)} 0-0 {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
h1 = np.mean([r["p1"][0] for r in G]); a1 = np.mean([r["p1"][1] for r in G])
print(f" Poisson baseline P1 (H {h1:.3f} A {a1:.3f}): 0-0 {np.exp(-h1-a1):.3f}; P1 total var/mean {np.var([sum(r['p1']) for r in G],ddof=1)/np.mean([sum(r['p1']) for r in G]):.3f}")
print("\n[G6] home minus away regulation goals")
for nm, sel in (("train", tr), ("test", lambda r: not tr(r)), ("all", lambda r: True)):
    x = [r["reg"][0] - r["reg"][1] for r in G if sel(r)]; m, ci = bm(x)
    print(f" {nm}: n={len(x)} diff {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]")
