"""Late-window study (minutes 8-14 of the 15): model-free. For each minute and price bucket, buy at the displayed ask and (a) hold to settlement, (b) scalp: sell at the next minute's bid.
Realistic fills: taker both ways, fees included. Chronological split: first 60% vs last 40% to see if it is stable."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import backtest as B
W = B.build(); A = B.arrays(W); order = np.argsort(A["t"]); n = len(order); cut = int(n * 0.6); halves = {"first60": order[:cut], "last40": order[cut:]}
ya, yb, y = A["ya"], A["yb"], A["y"]; na = 1 - yb; nb = 1 - ya
buckets = [(0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.85), (0.85, 0.93), (0.93, 0.99)]
res = []
for k in range(8, 14):
    for side, ask, bid, win in (("YES", ya, yb, lambda i: y[i] == 1), ("NO", na, nb, lambda i: y[i] == 0)):
        for lo, hi in buckets:
            row = dict(minute=k, side=side, bucket=f"{lo:.2f}-{hi:.2f}")
            for hn, idx in halves.items():
                a = ask[idx, k]; ok = np.isfinite(a) & (a >= lo) & (a < hi); ii = idx[ok]; a = a[ok]
                if len(ii) < 25: row[hn] = None; continue
                w = np.array([win(i) for i in ii], float); fee = B.fee(a); hold = (w - a - fee)
                nxt_b = bid[ii, k + 1]; okn = np.isfinite(nxt_b); scalp = (nxt_b - B.fee(nxt_b) - a - fee)[okn]
                row[hn] = dict(n=int(len(ii)), win=round(float(w.mean()), 3), avg_cost=round(float(a.mean()), 3), hold_roi=round(float(hold.sum() / (a + fee).sum()), 3), scalp_cents=round(float(scalp.mean() * 100), 2) if okn.any() else None)
            res.append(row)
json.dump(res, open("btc/late_results.json", "w"), indent=1)
print("windows", n)
for r in res:
    if r["first60"] and r["last40"]:
        print(f"m{r['minute']:2d} {r['side']:3s} {r['bucket']}  first60 n={r['first60']['n']:4d} win {r['first60']['win']:.3f} cost {r['first60']['avg_cost']:.3f} holdROI {r['first60']['hold_roi']:+.3f} scalp {r['first60']['scalp_cents']}c | last40 n={r['last40']['n']:4d} win {r['last40']['win']:.3f} cost {r['last40']['avg_cost']:.3f} holdROI {r['last40']['hold_roi']:+.3f} scalp {r['last40']['scalp_cents']}c")
