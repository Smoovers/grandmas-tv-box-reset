"""Lead-lag test on the 15-second btc_log.jsonl: does a Coinbase move over the last 30-60s predict the NEXT change in Kalshi's mid (stale quotes)?
Only counts as exploitable if the predicted move exceeds the half-spread plus fees."""
import json, sys, numpy as np, pandas as pd
rows = [json.loads(l) for l in open("btc_log.jsonl")]
D = pd.DataFrame(rows); D["t"] = pd.to_datetime(D.t); D = D.dropna(subset=["ya", "yb", "S"]).sort_values(["m", "t"]); D["mid"] = (D.ya + D.yb) / 2; D["spr"] = D.ya - D.yb
print("rows", len(D), "markets", D.m.nunique(), D.t.min(), D.t.max(), "median spread", D.spr.median())
out = {}
for back in (2, 4):                      # 30s, 60s lookback (15s polls)
    for fwd in (2, 4, 8):                # 30s, 60s, 120s ahead
        g = D.groupby("m"); D["r"] = g.S.transform(lambda s: np.log(s / s.shift(back))); D["dm"] = g.mid.shift(-fwd) - D.mid
        x = D.dropna(subset=["r", "dm"]); x = x[(x.tau > 1.5) & (x.mid.between(0.1, 0.9))]
        if len(x) < 200: continue
        c = np.corrcoef(x.r, x.dm)[0, 1]; b = np.polyfit(x.r * 1e4, x.dm * 100, 1)[0]
        big = x[abs(x.r) > x.r.abs().quantile(0.9)]; mv = (np.sign(big.r) * big.dm).mean() * 100
        out[f"back{back*15}s_fwd{fwd*15}s"] = dict(n=len(x), corr=round(c, 3), cents_per_1bp=round(b, 3), top10pct_signed_move_cents=round(mv, 2))
        print(f"lookback {back*15}s -> next {fwd*15}s: n={len(x)} corr={c:+.3f}  mid moves {b:+.3f}c per 1bp Coinbase move; top-decile signed move {mv:+.2f}c (spread {D.spr.median()*100:.1f}c)")
json.dump(out, open("btc/leadlag_results.json", "w"), indent=1)
