"""Cycle 43 soccer: does 2H stoppage length depend on game state? (guesses written BEFORE running)
G1 each 2H goal adds >=0.3 min of stoppage. G2 each 2H red card adds >=0.8 min. G3 each 2H sub adds ~0.1 min (>=0.05). G4 delays (VAR/injury 'Start Delay') add >=1 min each.
G5 close games (|diff|<=1 at 90) have longer stoppage than decided (>=3) by >=0.3 min. G6 conditional model beats mean-only out of time on RMSE and stoppage goals scale with predicted S.
Train < 2025-08-01, test after; bootstrap over games."""
import gzip, json, glob, re, numpy as np
def parse(c):
    m = re.match(r"(\d+)'(?:\+(\d+)')?", c or ""); return (int(m.group(1)), int(m.group(2) or 0)) if m else None
R = []
for f in sorted(glob.glob("data/espn/*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r["status"] != "STATUS_FULL_TIME" or len(r["teams"]) != 2: continue
        er = None; g2 = r2 = s2 = y2 = d2 = 0; st = 0; h = a = 0
        home = next(t for t in r["teams"] if t["ha"] == "home")["id"]
        for e in r["events"]:
            p = parse(e["clk"]); 
            if not p: continue
            if e["t"] == "End Regular Time": er = p[1]; continue
            second = p[0] > 45 or (p[0] == 45 and p[1] == 0 and False)
            if not second: continue
            if e["goal"]: g2 += 1; st += (p[0] == 90 and p[1] > 0)
            elif e["t"] == "Red Card": r2 += 1
            elif e["t"] == "Substitution": s2 += 1
            elif e["t"] == "Yellow Card": y2 += 1
            elif e["t"] == "Start Delay": d2 += 1
        try: diff = abs(int(r["teams"][0]["score"]) - int(r["teams"][1]["score"]))
        except Exception: continue
        if er is None or er > 20: continue
        R.append((r["date"][:10], er, g2, r2, s2, y2, d2, diff, st, r["id"]))
print("games", len(R))
A = np.array([x[1:9] for x in R], float); S = A[:, 0]; D = np.array([x[0] for x in R]); ST = A[:, 7] if False else np.array([x[8] for x in R], float)
tr = D < "2025-08-01"; te = ~tr; print("train", tr.sum(), "test", te.sum(), "mean S", S[tr].mean())
X = np.column_stack([np.ones(len(A)), A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5], (A[:, 6] <= 1).astype(float)])
names = ["const", "goals2H", "reds2H", "subs2H", "yellows2H", "delays", "close"]
def ols(Xt, yt): return np.linalg.lstsq(Xt, yt, rcond=None)[0]
rng = np.random.default_rng(1); idx = np.where(tr)[0]
b = ols(X[tr], S[tr]); bs = []
for _ in range(1000):
    j = rng.choice(idx, len(idx)); bs.append(ols(X[j], S[j]))
bs = np.array(bs)
for i, n in enumerate(names): print(f"{n:9s} {b[i]:+.3f} [{np.percentile(bs[:,i],2.5):+.3f},{np.percentile(bs[:,i],97.5):+.3f}]")
p = X[te] @ b; mse_c = np.mean((S[te] - p) ** 2); mse_m = np.mean((S[te] - S[tr].mean()) ** 2)
ti = np.where(te)[0]; gains = []
for _ in range(1000):
    j = rng.choice(len(ti), len(ti)); gains.append(np.mean((S[te][j] - S[tr].mean()) ** 2 - (S[te][j] - p[j]) ** 2))
print(f"TEST MSE mean-only {mse_m:.3f} cond {mse_c:.3f} gain {mse_m-mse_c:.3f} [{np.percentile(gains,2.5):.3f},{np.percentile(gains,97.5):.3f}] R2 {1-mse_c/mse_m:.3f}")
# stoppage goals vs predicted S (test), tercile
q = np.quantile(p, [1/3, 2/3]); k = np.digitize(p, q)
for t in range(3):
    m = k == t; print(f"pred-S tercile {t}: n={m.sum()} mean S {S[te][m].mean():.2f} 2H-stoppage goals/game {ST[te][m].mean():.3f}")
tot = ST[te]; sl = np.polyfit(S[te], tot, 1); print("stoppage goals per game vs actual S slope", sl)
