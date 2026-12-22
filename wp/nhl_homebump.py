"""NHL home-leader bump replication, out of time. Usage: nhl_homebump.py <sched dir with s2025/s2026/s2027.parquet> <out cache json>
GUESSES written BEFORE running (cycle 14, 2026-12-22):
 1. Cycle 10 found a 1-goal home leader holds ~4-7 pts more than an away leader (2025-26+ games mixed with 2024-25). Prediction: pooled gap replicates in BOTH halves (train season 2025 and test 2026+2027) at >=+2 pts.
 2. But home ice itself fell (home win 55.4% in 2024-25 vs 51.9% since), so the test-half gap will be SMALLER than train (< +3 pts).
 3. Up-2 leads show no home/away gap in either half (|gap|<2 pts).
"""
import sys, os, json, math, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
D, CACHE = sys.argv[1], sys.argv[2]
S = pd.concat([pd.read_parquet(f"{D}/s{y}.parquet") for y in (2025, 2026, 2027)])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
def get(g):
    for _ in range(3):
        try:
            d = requests.get(f"https://raw.githubusercontent.com/sportsdataverse/fastRhockey-nhl-raw/main/nhl/json/final/{g}.json", timeout=60).json()
            goals = []
            for p in d.get("scoring", []):
                pn = p["periodDescriptor"]["number"]; pt = p["periodDescriptor"]["periodType"]
                for x in p["goals"]:
                    mm, ss = x["timeInPeriod"].split(":"); goals.append((pn, pt, int(mm) * 60 + int(ss), x["homeScore"], x["awayScore"]))
            return int(g), goals
        except Exception: pass
    return int(g), None
if os.path.exists(CACHE): R = {int(k): v for k, v in json.load(open(CACHE)).items()}
else:
    with ThreadPoolExecutor(32) as ex: R = dict(ex.map(get, S.game_id.tolist()))
    json.dump(R, open(CACHE, "w"))
print("ok", sum(v is not None for v in R.values()), "of", len(S))
SN = {"endP2": 2400, "10min": 3000, "5min": 3300, "2min": 3480}
rows = []
for r in S.itertuples():
    v = R.get(int(r.game_id))
    if v is None: continue
    gl = [g for g in v if g[1] == "REG"]; hw = int(r.home_score > r.away_score)
    for nm, T in SN.items():
        h = a = 0
        for pn, pt, s, hs, as_ in gl:
            if (pn - 1) * 1200 + s <= T: h, a = hs, as_
            else: break
        rows.append(dict(season=r.season, snap=nm, sd=h - a, hw=hw))
X = pd.DataFrame(rows); X["half"] = np.where(X.season <= 2025, "train(2024-25)", "test(2025-27)")
def f(s): return f"{s.mean()*100:5.1f}% n={len(s):4d} +/-{1.96*math.sqrt(max(s.mean()*(1-s.mean()),1e-9)/max(len(s),1))*100:.1f}"
for k in (1, 2):
    print(f"\n== lead {k}: leader hold % by home/away leader ==")
    for hf in ("train(2024-25)", "test(2025-27)", "ALL"):
        for nm in SN:
            g = X[(X.snap == nm) & (X.sd.abs() == k)]
            if hf != "ALL": g = g[g.half == hf]
            hl = g[g.sd > 0].hw; al_ = 1 - g[g.sd < 0].hw
            gap = hl.mean() - al_.mean(); se = math.sqrt(hl.var() / len(hl) + al_.var() / len(al_))
            print(f" {hf:15s} {nm:6s} home leader {f(hl)} | away leader {f(al_)} | gap {gap*100:+.1f} +/-{1.96*se*100:.1f}")
# pooled over snapshots 5min+2min+10min: weighted gap per half (shared games so CI optimistic)
for hf in ("train(2024-25)", "test(2025-27)"):
    g = X[(X.snap == "10min") & (X.sd.abs() == 1) & (X.half == hf)]
    hl = g[g.sd > 0].hw; al_ = 1 - g[g.sd < 0].hw; print(hf, "10min lead1 gap", round((hl.mean() - al_.mean()) * 100, 1))
