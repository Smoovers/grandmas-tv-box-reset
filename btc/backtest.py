"""BTC 15-minute (KXBTC15M) backtest. PAPER/HISTORY ONLY. Runs on Actions (needs Kalshi + Coinbase).

Data: every settled KXBTC15M market of the last DAYS days, its real 1-minute yes bid/ask candles, and Coinbase 1-minute BTC prices.
Model: fair P(Up) = Phi( ln(S/K) / (vol * sqrt(minutes_left + extra)) ), optional fat tails (Student t).
Search: N_CONFIGS random strategy configs, picked on TRAIN (first 60%), chosen on VALIDATION (next 20%), reported on TEST (last 20%, never used to choose).
Then 20,000 bootstrap resamples of the chosen config's test trades. Honest rule: only TEST counts.
"""
import os, sys, json, gzip, time, math, urllib.parse, urllib.request
from datetime import datetime, timezone, timedelta
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import numpy as np
from scipy.special import ndtr, stdtr
import scanner as S

DAYS = int(os.environ.get("DAYS", "33")); N_CONFIGS = int(os.environ.get("N_CONFIGS", "100000")); SEED = int(os.environ.get("SEED", "7"))
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
NOW = datetime.now(timezone.utc)


def kget(path):
    err = ""
    for i in range(6):
        try: time.sleep(0.12); return S.get_json(S.KALSHI + path)
        except Exception as e:
            err = str(e)[:80]; time.sleep(1.5 * (i + 1))
    print("  fail", path[:90], err); return None


def ts(s): return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def settled_markets():
    f = os.path.join(CACHE, f"markets_{DAYS}.json.gz")
    out, cursor = [], None; min_ts = int((NOW - timedelta(days=DAYS)).timestamp())
    while True:
        q = {"series_ticker": "KXBTC15M", "status": "settled", "limit": 1000, "min_close_ts": min_ts}
        if cursor: q["cursor"] = cursor
        d = kget("/markets?" + urllib.parse.urlencode(q))
        if not d: break
        out += d.get("markets", []); cursor = d.get("cursor")
        if not cursor: break
    return out


def fp(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def candles(m):
    f = os.path.join(CACHE, "c_" + m["ticker"] + ".json")
    if os.path.exists(f): return json.load(open(f))
    o, c = ts(m["open_time"]), ts(m["close_time"])
    d = kget(f"/series/KXBTC15M/markets/{m['ticker']}/candlesticks?start_ts={o}&end_ts={c+60}&period_interval=1")
    if not d: return None
    rows = []
    for k in d.get("candlesticks", []):
        ya, yb = k.get("yes_ask") or {}, k.get("yes_bid") or {}
        rows.append([k["end_period_ts"], fp(ya.get("close_dollars")), fp(yb.get("close_dollars")), fp(k.get("volume_fp"))])
    json.dump(rows, open(f, "w")); return rows


def coinbase(t0, t1):
    f = os.path.join(CACHE, f"cb_{t0}_{t1}.json.gz")
    if os.path.exists(f): return json.load(gzip.open(f, "rt"))
    px = {}; t = t0
    while t < t1:
        e = min(t + 300 * 60, t1)
        u = "https://api.exchange.coinbase.com/products/BTC-USD/candles?" + urllib.parse.urlencode(
            {"granularity": 60, "start": datetime.fromtimestamp(t, timezone.utc).isoformat(), "end": datetime.fromtimestamp(e, timezone.utc).isoformat()})
        for i in range(5):
            try:
                time.sleep(0.15); r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "kalshi-scanner"}), timeout=25))
                for c in r: px[int(c[0])] = float(c[4])      # candle start -> close
                break
            except Exception as ex: time.sleep(1 + i); err = str(ex)[:60]
        else: print("  coinbase fail", t, err)
        t = e
    json.dump({str(k): v for k, v in px.items()}, gzip.open(f, "wt")); return {str(k): v for k, v in px.items()}


def fee(p): return np.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100


def build():
    mk = [m for m in settled_markets() if m.get("result") in ("yes", "no") and m.get("floor_strike")]
    mk.sort(key=lambda m: m["close_time"]); print("settled markets:", len(mk))
    t0 = ts(mk[0]["open_time"]) - 4 * 3600; t1 = ts(mk[-1]["close_time"]) + 120
    cb = coinbase(t0, t1); cb = {int(k): v for k, v in cb.items()}; print("coinbase minutes:", len(cb))
    W = []; keys = sorted(cb)
    def px_at(t):                       # price at time t = close of the candle that started at t-60
        for off in (0, 60, 120):
            v = cb.get(t - 60 - off)
            if v: return v
    for i, m in enumerate(mk):
        if i % 300 == 0: print("  candles", i, "/", len(mk))
        c = candles(m)
        if not c: continue
        o, cl = ts(m["open_time"]), ts(m["close_time"]); K = float(m["floor_strike"])
        by = {r[0]: r for r in c}
        lnsk = np.full(15, np.nan); sig = np.full(15, np.nan); tau = np.full(15, np.nan); ya = np.full(15, np.nan); yb = np.full(15, np.nan); vol = np.zeros(15)
        for k in range(1, 15):
            te = o + 60 * k; S_ = px_at(te); q = by.get(te)
            if S_ is None or q is None or q[1] is None or q[2] is None: continue
            rets = [math.log(cb[x] / cb[x - 60]) for x in range(te - 3600, te, 60) if x in cb and (x - 60) in cb]
            if len(rets) < 30: continue
            lnsk[k] = math.log(S_ / K); sig[k] = float(np.std(rets)); tau[k] = (cl - te) / 60; ya[k] = q[1]; yb[k] = q[2]; vol[k] = q[3] or 0
        W.append(dict(t=o, y=1 if m["result"] == "yes" else 0, lnsk=lnsk, sig=sig, tau=tau, ya=ya, yb=yb, vol=vol, exp=fp(m.get("expiration_value")), K=K, close=cl))
    return W


def arrays(W):
    A = {k: np.stack([w[k] for w in W]) for k in ("lnsk", "sig", "tau", "ya", "yb", "vol")}; A["y"] = np.array([w["y"] for w in W]); A["t"] = np.array([w["t"] for w in W]); return A


def fair_yes(A, kvol, extra, df):
    z = A["lnsk"] / (A["sig"] * kvol * np.sqrt(np.maximum(A["tau"] + extra, 0.05)))
    return ndtr(z) if df is None else stdtr(df, z * math.sqrt(df / (df - 2.0)))


def run_cfg(A, idx, c):
    f = fair_yes(A, c["kvol"], c["extra"], c["df"])[idx]; ya, yb = A["ya"][idx], A["yb"][idx]; y = A["y"][idx]
    na = 1 - yb                                                   # NO ask = 1 - yes bid
    eY = f - ya - fee(ya); eN = (1 - f) - na - fee(na)
    mins = np.arange(15)[None, :]; inwin = (mins >= c["m_lo"]) & (mins <= c["m_hi"])
    okY = inwin & (eY >= c["thr"]) & (ya >= c["plo"]) & (ya <= c["phi"]) & (c["side"] != "no")
    okN = inwin & (eN >= c["thr"]) & (na >= c["plo"]) & (na <= c["phi"]) & (c["side"] != "yes")
    okY &= np.isfinite(eY); okN &= np.isfinite(eN)
    sc = np.where(okY, eY, -9); scN = np.where(okN, eN, -9)
    first = np.argmax((okY | okN), axis=1); has = (okY | okN).any(axis=1); r = np.arange(len(idx))
    useY = has & (sc[r, first] >= scN[r, first]); useN = has & ~useY
    cost = np.where(useY, ya[r, first], np.where(useN, na[r, first], 0)); fe = fee(cost)
    lo = c.get("lim_off")
    if lo:                                          # LIMIT entry: rest a bid lo below the ask; filled only if a later minute's observed ask falls to it; maker fee = 25% of taker (conservative)
        ap = np.where(useY[:, None], ya, na); L = cost - lo
        wnd = (mins > first[:, None]) & (mins <= first[:, None] + c["lim_wait"]); hit = wnd & np.isfinite(ap) & (ap <= L[:, None]) & has[:, None]
        filled = hit.any(axis=1); fk = np.argmax(hit, axis=1)
        has = has & filled; first = np.where(filled, fk, first); cost = np.where(filled, L, 0.0); fe = 0.25 * fee(cost)
        useY = useY & has; useN = useN & has
    win = np.where(useY, y == 1, y == 0)
    pnl = np.where(has, np.where(win, 1 - cost - fe, -cost - fe), 0.0); risk = np.where(has, cost + fe, 0.0)
    tk, sp = c.get("take"), c.get("stop")
    if (tk is not None or sp is not None) and has.any():            # active exit: sell at the observed bid on a later minute (take profit / cut loss)
        bp = np.where(useY[:, None], yb, 1 - ya); later = mins > first[:, None]; c0 = cost[:, None]
        trig = np.zeros_like(later)
        if tk is not None: trig |= (bp >= c0 + tk)
        if sp is not None: trig |= (bp <= c0 - sp)
        trig &= later & np.isfinite(bp) & has[:, None]
        ex = trig.any(axis=1); k = np.argmax(trig, axis=1); sell = np.where(ex, bp[r, k], 0.0)
        pnl = np.where(ex, sell - fee(sell) - cost - fe, pnl)
    pside = np.where(useY, f[r, first], 1 - f[r, first])
    return pnl, risk, has, pside, cost + fe


def roi(pnl, risk): return float(pnl.sum() / risk.sum()) if risk.sum() > 0 else float("nan")


def main():
    W = build(); n = len(W); print("windows with usable data:", n)
    A = arrays(W); order = np.argsort(A["t"]); n1, n2 = int(n * 0.6), int(n * 0.8)
    tr, va, te = order[:n1], order[n1:n2], order[n2:]
    rng = np.random.default_rng(SEED); cfgs = []
    for _ in range(N_CONFIGS):
        lo = int(rng.integers(1, 11)); hi = int(rng.integers(lo, 14))
        cfgs.append(dict(m_lo=lo, m_hi=hi, thr=float(rng.uniform(0.02, 0.25)), kvol=float(rng.uniform(0.6, 1.6)), extra=float(rng.choice([0, 0.33, 0.5, 1.0])),
                         df=[None, 3, 4, 6, 10][int(rng.integers(0, 5))], plo=float(rng.uniform(0.05, 0.35)), phi=float(rng.uniform(0.65, 0.95)), side=str(rng.choice(["both", "yes", "no"])),
                         take=[None, 0.05, 0.08, 0.12, 0.2, 0.3][int(rng.integers(0, 6))], stop=[None, 0.08, 0.12, 0.2, 0.3][int(rng.integers(0, 5))],
                         lim_off=[None, None, None, 0.02, 0.03, 0.05, 0.08][int(rng.integers(0, 7))], lim_wait=int(rng.integers(1, 4))))
    res = []
    for i, c in enumerate(cfgs):
        p, r, h = run_cfg(A, tr, c)[:3]; pv, rv, hv = run_cfg(A, va, c)[:3]; pt, rt, ht = run_cfg(A, te, c)[:3]
        res.append((roi(p, r), int(h.sum()), roi(pv, rv), int(hv.sum()), roi(pt, rt), int(ht.sum())))
    R = np.array(res, dtype=float)
    ok = (R[:, 1] >= 100) & (R[:, 3] >= 30) & (R[:, 5] >= 30)
    top = [i for i in np.argsort(-np.nan_to_num(R[:, 0], nan=-9)) if R[i, 1] >= 100][:50]
    best = max(top, key=lambda i: np.nan_to_num(R[i, 2], nan=-9)) if top else None
    out = {"windows": n, "train": len(tr), "val": len(va), "test": len(te), "configs": N_CONFIGS, "span": [datetime.fromtimestamp(int(A['t'].min()), timezone.utc).isoformat(), datetime.fromtimestamp(int(A['t'].max()), timezone.utc).isoformat()]}
    out["null"] = {"configs_with_enough_trades": int(ok.sum()), "frac_positive_test": float(np.mean(R[ok, 4] > 0)) if ok.any() else None,
                   "median_test_roi": float(np.nanmedian(R[ok, 4])) if ok.any() else None, "p90_test_roi": float(np.nanpercentile(R[ok, 4], 90)) if ok.any() else None}
    if best is not None:
        c = cfgs[best]; pt, rt, ht, ps, cst = run_cfg(A, te, c); tp = pt[ht]; tr_ = rt[ht]
        boots = []
        for _ in range(20000):
            s = rng.integers(0, len(tp), len(tp)); boots.append(tp[s].sum() / tr_[s].sum())
        boots = np.array(boots)
        out["chosen"] = dict(cfg=c, train_roi=R[best, 0], train_trades=int(R[best, 1]), val_roi=R[best, 2], val_trades=int(R[best, 3]), test_roi=R[best, 4], test_trades=int(R[best, 5]),
                             boot20000=dict(p05=float(np.percentile(boots, 5)), median=float(np.median(boots)), p95=float(np.percentile(boots, 95)), p_roi_gt_0=float((boots > 0).mean())))
    if best is not None:
        # quarter Kelly with 0.6 haircut on the model's edge, $100 start, replayed over the TEST trades in time order, plus 20,000 one-week bootstrap paths
        def kelly_path(prof, cost_, pr_, start=100.0):
            b = start
            for pnl_, cs, pp in zip(prof, cost_, pr_):
                pe = 0.5 + 0.6 * (pp - 0.5) if False else pp
                edge_ = max(pe - cs, 0.0) * 0.6                    # haircut the edge, not the probability
                fk = 0.25 * edge_ / (1 - cs) if cs < 0.995 else 0.0
                fk = min(fk, 0.05)                                  # per-trade cap: 5% of bankroll
                n_ = (fk * b) / cs if cs > 0 else 0
                b += n_ * pnl_ / (1.0) * (1.0) / 1.0 if False else n_ * pnl_
                b = max(b, 0.0)
            return b
        ords = np.argsort(A["t"][te][ht]); pr, cc, ss = tp[ords], cst[ht][ords], ps[ht][ords]
        out["quarter_kelly_test_replay"] = dict(start=100.0, end=kelly_path(pr, cc, ss), trades=int(len(pr)), test_days=float((A["t"][te].max() - A["t"][te].min()) / 86400))
        tpd = len(pr) / max(out["quarter_kelly_test_replay"]["test_days"], 1e-9); wk = max(int(round(tpd * 7)), 1); ends = []
        for _ in range(20000):
            s_ = rng.integers(0, len(pr), wk); ends.append(kelly_path(pr[s_], cc[s_], ss[s_]))
        ends = np.array(ends); out["one_week_100_bootstrap"] = dict(trades_per_week=wk, p05=float(np.percentile(ends, 5)), p25=float(np.percentile(ends, 25)), median=float(np.median(ends)), p75=float(np.percentile(ends, 75)), p95=float(np.percentile(ends, 95)), p_ge_1000=float((ends >= 1000).mean()), p_ge_10000=float((ends >= 10000).mean()), p_below_50=float((ends < 50).mean()))
    # model quality gate: Brier vs Kalshi mid at the same minutes (test windows only)
    gate = {}
    f = fair_yes(A, 1.0, 0.33, None); mid = (A["ya"] + A["yb"]) / 2; y = A["y"][:, None] * np.ones((1, 15))
    for k in (3, 6, 9, 12):
        m_ = np.isfinite(f[:, k]) & np.isfinite(mid[:, k])
        if m_.sum() > 50:
            bm = float(np.mean((f[m_, k] - y[m_, k]) ** 2)); bk = float(np.mean((mid[m_, k] - y[m_, k]) ** 2)); gate[f"minute{k}"] = dict(n=int(m_.sum()), brier_model=bm, brier_kalshi=bk, bss=1 - bm / bk)
    out["brier_gate_all_windows"] = gate
    ex = [(w["exp"], w["K"]) for w in W if w["exp"]]; out["note"] = "BSS>0 means model beats Kalshi mid. Test ROI is per $ risked, flat 1 contract, taker fills at displayed quote (depth not modelled)."
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
