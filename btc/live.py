"""BTC 15-minute live alerter (PAPER ONLY, read-only). Alerts via GitHub issues; never places an order.
Every POLL seconds: current open KXBTC15M window, Coinbase price + 60-min realized vol -> fair P(Up) -> compare with Kalshi's REAL yes bid/ask.
ENTRY alert when edge after fee >= thr for PERSIST polls inside the allowed minutes. EXIT alert only to cut a loss (fair says holding is worse than selling) .
Quarter Kelly (0.6 edge haircut, 5% cap) on a paper bank. Every sample is logged for calibration (btc_log.jsonl)."""
import os, sys, json, math, time, urllib.parse, urllib.request
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import scanner as S
from statistics import NormalDist
P = dict(kvol=1.0, extra=0.33, thr=0.15, m_lo=3, m_hi=11, plo=0.15, phi=0.85, persist=3, max_per_hour=4)
pf = os.path.join(HERE, "params.json")
if os.path.exists(pf): P.update(json.load(open(pf)))
POLL = 15; STATE_F = os.path.join(ROOT, "btc_state.json"); LOG_F = os.path.join(ROOT, "btc_log.jsonl"); ND = NormalDist()


def cb(path):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request("https://api.exchange.coinbase.com" + path, headers={"User-Agent": "kalshi-scanner"}), timeout=15))
        except Exception: time.sleep(1 + i)


def vol_per_min():
    c = cb("/products/BTC-USD/candles?granularity=60")
    if not c or len(c) < 31: return None
    cl = [x[4] for x in sorted(c)][-61:]; r = [math.log(cl[i + 1] / cl[i]) for i in range(len(cl) - 1)]; m = sum(r) / len(r)
    return math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1))


def load():
    return json.load(open(STATE_F)) if os.path.exists(STATE_F) else {"bank": 100.0, "open": {}, "closed": [], "seen": {}}


def fee(p): return math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100


def run(minutes):
    st = load(); end = time.time() + minutes * 60; sig = None; last_v = 0; poll = 0
    while True:
        poll += 1; t0 = time.time(); now = datetime.now(timezone.utc)
        if t0 - last_v > 60 or sig is None: sig = vol_per_min() or sig; last_v = t0
        tk = cb("/products/BTC-USD/ticker"); S_ = float(tk["price"]) if tk else None
        d = None
        try: d = S.get_json(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "open", "limit": 5}))
        except Exception as e: print("kalshi err", str(e)[:60])
        for m in (d or {}).get("markets", []):
            o = S.parse_time(m["open_time"]); c = S.parse_time(m["close_time"])
            if not (o <= now < c): continue
            K = float(m["floor_strike"]); ya, yb = S.price(m, "yes_ask"), S.price(m, "yes_bid"); mk = m["ticker"]
            if S_ is None or sig is None or ya is None or yb is None: continue
            mins_in = (now - o).total_seconds() / 60; tau = (c - now).total_seconds() / 60
            z = math.log(S_ / K) / (sig * P["kvol"] * math.sqrt(max(tau + P["extra"], 0.05))); fair = ND.cdf(z)
            with open(LOG_F, "a") as f: f.write(json.dumps(dict(t=now.isoformat(timespec="seconds"), m=mk, S=S_, K=K, tau=round(tau, 2), sig=sig, fair=round(fair, 4), ya=ya, yb=yb)) + "\n")
            print(f"  {mk} min {mins_in:.1f} S {S_:.0f} K {K:.0f} fair {fair:.0%} kalshi {yb:.2f}/{ya:.2f}")
            held = st["open"].get(mk)
            if held:                                                            # manage: cut losses only
                bid = yb if held["side"] == "YES" else 1 - ya; fv = fair if held["side"] == "YES" else 1 - fair
                if bid < held["ask"] and bid - fee(bid) >= fv - 0.02 and tau > 1.0:
                    pnl = (bid - fee(bid) - held["ask"] - held["fee"]) * held["n"]; held.update(result="CUT", pnl=round(pnl, 2), exit=f"sold {bid:.2f}")
                    st["closed"].append(held); del st["open"][mk]; st["bank"] = round(st["bank"] + pnl, 2)
                    S.create_issue(f"BTC15 EXIT (paper): {held['side']} cut @ {bid:.2f}", f"PAPER ONLY. Sell {held['side']} on {mk}: bid {bid:.2f}, model now {fv:.0%}. Loss {pnl:+.2f}.")
                continue
            if mk in [x["ticker"] for x in st["closed"]]: continue
            ok = P["m_lo"] <= mins_in <= P["m_hi"]
            for side, fv, ask, bid in (("YES", fair, ya, yb), ("NO", 1 - fair, 1 - yb, 1 - ya)):
                key = mk + side; e = fv - ask - fee(ask) if (ok and P["plo"] <= ask <= P["phi"] and (ask - bid) <= 0.06) else -1
                st["seen"][key] = st["seen"].get(key, 0) + 1 if e >= P["thr"] else 0
                recent = [x for x in list(st["open"].values()) + st["closed"] if (now - S.parse_time(x["t"])).total_seconds() < 3600]
                if st["seen"][key] >= P["persist"] and len(recent) < P["max_per_hour"]:
                    cost = ask + fee(ask); kf = min(0.25 * 0.6 * max(fv - cost, 0) / (1 - cost), 0.05); n = max(int(kf * st["bank"] // cost), 1)
                    st["open"][mk] = dict(ticker=mk, side=side, ask=ask, fee=fee(ask), n=n, fair=round(fv, 4), t=now.isoformat(timespec="seconds"), K=K, S=S_)
                    S.create_issue(f"BTC15 ENTRY (paper): BUY {side} @ {ask:.2f} ({mk[-8:]})",
                        f"PAPER ONLY. Window closes in {tau:.1f} min. BTC {S_:.0f} vs strike {K:.0f}. Model {fv:.0%}, Kalshi ask {ask:.2f} (fee ~{fee(ask):.2f}), edge {e*100:.1f} pts. Quarter-Kelly paper size {n} contracts (~${n*cost:.2f}).\nPlan: hold to the close unless an EXIT alert says cut. Do not trade the last 2 minutes.")
                    break
        # settle finished windows
        for mk, h in list(st["open"].items()):
            try: mm = S.get_json(S.KALSHI + "/markets/" + mk)["market"]
            except Exception: continue
            if mm.get("result") in ("yes", "no"):
                win = (mm["result"] == "yes") == (h["side"] == "YES"); pnl = ((1 - h["ask"] - h["fee"]) if win else -(h["ask"] + h["fee"])) * h["n"]
                h.update(result="WIN" if win else "LOSS", pnl=round(pnl, 2), exit="settle"); st["closed"].append(h); del st["open"][mk]; st["bank"] = round(st["bank"] + pnl, 2)
        json.dump(st, open(STATE_F, "w"), indent=1)
        if time.time() + POLL >= end: break
        time.sleep(max(POLL - (time.time() - t0), 1))
    print("paper bank", st["bank"], "closed", len(st["closed"]))


if __name__ == "__main__": run(float(sys.argv[1]) if len(sys.argv) > 1 else 5)
