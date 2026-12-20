"""Chart-reading test: do technical-analysis features (momentum, RSI, breakout, mean-reversion, vol regime) predict BTC 15m outcomes
BEYOND what Kalshi's own price already says? Walk-forward, out-of-time. Paper research only."""
import os, sys, json, math, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import backtest as B
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
mk = [m for m in B.settled_markets() if m.get("result") in ("yes", "no") and m.get("floor_strike")]; mk.sort(key=lambda m: m["close_time"])
t0 = B.ts(mk[0]["open_time"]) - 4 * 3600; t1 = B.ts(mk[-1]["close_time"]) + 120
cb = {int(k): v for k, v in B.coinbase(t0, t1).items()}
def px(t):
    for off in (0, 60, 120):
        v = cb.get(t - 60 - off)
        if v: return v
def rsi(cl):
    d = np.diff(cl); g = d[d > 0].sum(); l = -d[d < 0].sum(); return 50.0 if g + l == 0 else 100 * g / (g + l)
rows = []
for m in mk:
    c = B.candles(m)
    if not c: continue
    o, cl = B.ts(m["open_time"]), B.ts(m["close_time"]); K = float(m["floor_strike"]); by = {r[0]: r for r in c}; y = 1 if m["result"] == "yes" else 0
    for k in (3, 6, 9):
        te = o + 60 * k; q = by.get(te); S = px(te)
        if S is None or q is None or q[1] is None or q[2] is None: continue
        hist = [px(te - 60 * j) for j in range(0, 61)]
        if any(h is None for h in hist): continue
        h = np.array(hist[::-1]); r1 = np.diff(np.log(h)); sig = r1.std() or 1e-6; tau = (cl - te) / 60
        mid = (q[1] + q[2]) / 2; mid = min(max(mid, 0.02), 0.98)
        z = math.log(S / K) / (sig * math.sqrt(max(tau, 0.3)))
        rows.append(dict(t=o, y=y, k=k, mid=mid, z=z, lm=math.log(mid / (1 - mid)),
            m1=np.log(h[-1] / h[-2]) / sig, m5=np.log(h[-1] / h[-6]) / (sig * math.sqrt(5)), m15=np.log(h[-1] / h[-16]) / (sig * math.sqrt(15)), m30=np.log(h[-1] / h[-31]) / (sig * math.sqrt(30)),
            rsi=(rsi(h[-15:]) - 50) / 25, brk_hi=(h[-1] - h[-31:].max()) / (sig * h[-1]), brk_lo=(h[-1] - h[-31:].min()) / (sig * h[-1]),
            mr=(h[-1] - h[-31:].mean()) / (sig * h[-1]), vr=math.log((r1[-5:].std() + 1e-9) / sig), accel=(np.log(h[-1] / h[-4]) - np.log(h[-4] / h[-7])) / (sig * math.sqrt(3))))
import pandas as pd
D = pd.DataFrame(rows).sort_values("t").reset_index(drop=True); n = len(D); print("rows", n)
TA = ["m1", "m5", "m15", "m30", "rsi", "brk_hi", "brk_lo", "mr", "vr", "accel"]
out = {}
for k in (3, 6, 9):
    d = D[D.k == k].reset_index(drop=True); cut = int(len(d) * 0.7); tr, te = d[:cut], d[cut:]
    res = {"n_train": len(tr), "n_test": len(te)}
    p_mid = te.mid.values; res["kalshi_mid"] = dict(ll=log_loss(te.y, p_mid), brier=brier_score_loss(te.y, p_mid))
    for name, f in {"fair_z_only": ["z"], "TA_only": TA, "mid+TA": ["lm"] + TA, "mid+TA+z": ["lm", "z"] + TA}.items():
        sd = tr[f].std() + 1e-9; mdl = LogisticRegression(C=0.3, max_iter=500).fit(tr[f] / sd, tr.y); p = mdl.predict_proba(te[f] / sd)[:, 1]
        res[name] = dict(ll=log_loss(te.y, p), brier=brier_score_loss(te.y, p), vs_mid_brier=brier_score_loss(te.y, p) - res["kalshi_mid"]["brier"])
        if name == "mid+TA": res["mid+TA"]["coefs"] = dict(zip(f, np.round(mdl.coef_[0], 3)))
    out[f"minute{k}"] = res; print(k, json.dumps(res, default=float)[:900])
json.dump(out, open("btc/ta_results.json", "w"), indent=1, default=float)
