"""NHL cycle 49 learn-the-game: OT/SO home edge, first-goal-wins vs Poisson, goal timing inside periods, goal clustering / momentum.
Usage: nhl_learn13.py <goals json.gz>  (reg season 2024-25..2026-27 3,224 games; train 2024-25, test 2025-26+; bootstrap over games)
GUESSES written BEFORE running (2026-12-24 cycle 49):
 G1 Home wins OT/SO games (tied after 60) 50-53%: coin flip, CI includes 50.
 G2 Shootouts alone: home 48-52% (pure coin flip).
 G3 First-goal team wins 68-72% (incl OT/SO) and that is within 2 pts of what constant-rate independent Poisson predicts.
 G4 Last 2 min of P1 and P2 score >=1.10x the period average rate; P1 first 2 min <=0.95x; P2 first 2 min >=1.10x (long change). 
 G5 Goals do not cluster: P(next goal within 120s | goal) within 10% of the flat-rate expectation.
 G6 Next goal after a goal (same period) is by the scoring team 45-55% (no momentum).
Market: none in repo -> baseline = flat-rate independent Poisson (what a naive in-game model assumes), graded vs results.
"""
import sys, json, gzip, numpy as np, pandas as pd
R = {int(k): v for k, v in json.load(gzip.open(sys.argv[1])).items() if v}
rng = np.random.default_rng(1)
G = []
for g, v in R.items():
    goals = [x for x in v["goals"] if x[1] == "REG"]
    G.append(dict(g=g, season=v["season"], last=v["last"], hs=v["hs"], as_=v["as_"], goals=goals))
train = lambda r: r["season"] <= 2025
def boot_mean(x, B=2000):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    bs = [x[rng.integers(0, n, n)].mean() for _ in range(B)]
    return m, np.percentile(bs, [2.5, 97.5])
print("games", len(G), "train", sum(train(r) for r in G))
print("\n[G1/G2] OT/SO")
for nm, sel in (("train", train), ("test", lambda r: not train(r)), ("all", lambda r: True)):
    ot = [r for r in G if sel(r) and r["last"] in ("OT", "SO")]
    hw = [int(r["hs"] > r["as_"]) for r in ot]; m, ci = boot_mean(hw)
    o = [int(r["hs"] > r["as_"]) for r in ot if r["last"] == "OT"]; s = [int(r["hs"] > r["as_"]) for r in ot if r["last"] == "SO"]
    print(f" {nm}: tied-after-60 n={len(ot)} home wins {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]; OT-decided n={len(o)} home {np.mean(o):.3f} [{boot_mean(o)[1][0]:.3f},{boot_mean(o)[1][1]:.3f}]; SO n={len(s)} home {np.mean(s):.3f} [{boot_mean(s)[1][0]:.3f},{boot_mean(s)[1][1]:.3f}]; share ending in OT {len(o)/len(ot):.3f}")
print("\n[G3] first-goal team wins")
rows = []
for r in G:
    if not r["goals"]: continue
    f = min(r["goals"], key=lambda z: (z[0], z[2]))
    first_home = f[3] > f[4]
    win = (r["hs"] > r["as_"]) == first_home
    rows.append(dict(season=r["season"], win=int(win), home=int(first_home), t=(f[0]-1)*1200+f[2], reg=int(r["last"] == "REG")))
F = pd.DataFrame(rows)
for nm, d in (("train", F[F.season <= 2025]), ("test", F[F.season > 2025]), ("all", F)):
    m, ci = boot_mean(d.win)
    print(f" {nm}: n={len(d)} first-goal team wins {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}]; home scored first {d.home.mean():.3f}; first scorer wins when home {d[d.home==1].win.mean():.3f} away {d[d.home==0].win.mean():.3f}")
for lo, hi in ((0, 600), (600, 1200), (1200, 2400), (2400, 3600)):
    d = F[(F.t >= lo) & (F.t < hi)]
    if len(d): print(f"   first goal at {lo//60}-{hi//60} min: n={len(d)} win {d.win.mean():.3f}")
# baseline: constant-rate independent Poisson, league per-team means from data, OT = coin flip w/ home tilt from data
hm = np.mean([sum(1 for x in r["goals"] if x[3] > 0) and 0 for r in G])
H = np.mean([max([x[3] for x in r["goals"]] + [0]) for r in G]); A = np.mean([max([x[4] for x in r["goals"]] + [0]) for r in G])
N = 400000; th = rng.exponential(1, N) ; 
def sim(H, A, N=400000):
    nh = rng.poisson(H, N); na = rng.poisson(A, N); win = np.zeros(N); cnt = 0
    tot = 0; w = 0
    for i in range(N):
        a, b = nh[i], na[i]
        if a + b == 0: continue
        pf = a / (a + b)  # first goal belongs to home w.p. a/(a+b) under equal time-uniform order
        # P(first scorer wins) = P(home first)*P(home wins | home first)... use exchangeable order: first goal is home w.p. a/(a+b)
        fh = rng.random() < pf
        hw = a > b if a != b else rng.random() < 0.5
        tot += 1; w += int(hw == fh)
    return w / tot
print(f" Poisson baseline (reg goals H {H:.2f} A {A:.2f}, ties coin-flipped): first-goal team wins {sim(H, A, 150000):.3f}")
print("\n[G4] goal rate by 2-min bin vs period mean (ratio, 95% CI by game)")
import collections
for p in (1, 2, 3):
    for nm, lo, hi in (("first 2min", 0, 120), ("last 2min", 1080, 1200)):
        num = []; 
        for r in G:
            c = sum(1 for x in r["goals"] if x[0] == p and lo <= x[2] < hi); t = sum(1 for x in r["goals"] if x[0] == p)
            num.append((c, t))
        a = np.array(num, float); 
        def ratio(a): return (a[:, 0].sum() / len(a)) / (a[:, 1].sum() / len(a) * 120 / 1200)
        bs = [ratio(a[rng.integers(0, len(a), len(a))]) for _ in range(1000)]
        print(f" P{p} {nm}: ratio {ratio(a):.2f} [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}]")
print("\n[G5/G6] clustering and momentum (consecutive REG goals in the same period)")
gaps = []; same = []; gm = []
for r in G:
    gs = sorted(r["goals"], key=lambda z: (z[0], z[2]))
    for a, b in zip(gs, gs[1:]):
        if a[0] != b[0]: continue
        gap = b[2] - a[2]; sh = int((a[3] > (gs[gs.index(a)-1][3] if gs.index(a) else 0)) == (b[3] > a[3]))
        gaps.append(gap); same.append(sh); gm.append(r["g"])
gaps = np.array(gaps); same = np.array(same)
# flat-rate expectation: within a period with k goals uniform, the gap between consecutive order stats ~ 1200/(k+1); use empirical per-period goal counts
exp = []
for r in G:
    for p in (1, 2, 3):
        k = sum(1 for x in r["goals"] if x[0] == p)
        if k >= 2:
            for _ in range(5):
                t = np.sort(rng.uniform(0, 1200, k)); exp += list(np.diff(t))
exp = np.array(exp)
print(f" n gaps {len(gaps)}; P(gap<=120s) obs {np.mean(gaps<=120):.3f} vs uniform-in-period baseline {np.mean(exp<=120):.3f}; median obs {np.median(gaps):.0f}s vs {np.median(exp):.0f}s")
m, ci = boot_mean(same); print(f" next goal by the same team that just scored: {m:.3f} [{ci[0]:.3f},{ci[1]:.3f}] (n={len(same)})")
q = same[gaps <= 120]; print(f"   within 120s: {q.mean():.3f} (n={len(q)})  later: {same[gaps>120].mean():.3f}")
