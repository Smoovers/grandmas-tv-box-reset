"""High-resolution data collector (read-only). Every ~3s: Coinbase ticker, Kalshi market REST quote AND Kalshi orderbook top-of-book, for the open KXBTC15M window.
Purpose: (1) measure how stale the REST market quote is versus the real orderbook, (2) measure the Coinbase->Kalshi lag at seconds resolution."""
import os, sys, json, time, urllib.parse, urllib.request
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import scanner as S
OUT = os.path.join(ROOT, "btc_fast.jsonl")
def cb():
    try: return float(json.load(urllib.request.urlopen(urllib.request.Request("https://api.exchange.coinbase.com/products/BTC-USD/ticker", headers={"User-Agent": "kalshi-scanner"}), timeout=8))["price"])
    except Exception: return None
def best(ob, side):
    a = (ob.get("orderbook_fp") or ob.get("orderbook") or {}).get(side) or (ob.get("orderbook_fp") or ob.get("orderbook") or {}).get(side + "_dollars")
    try: return max(float(p[0]) for p in a) if a else None
    except Exception: return None
def run(minutes):
    end = time.time() + minutes * 60; n = 0
    while time.time() < end:
        t0 = time.time(); now = datetime.now(timezone.utc)
        try:
            d = S.get_json(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "open", "limit": 5}))
            for m in d.get("markets", []):
                o, c = S.parse_time(m["open_time"]), S.parse_time(m["close_time"])
                if not (o <= now < c): continue
                s = cb(); ob = S.get_json(S.KALSHI + f"/markets/{m['ticker']}/orderbook"); n += 1
                if n == 1: print("orderbook keys", list(ob.keys()), json.dumps(ob)[:300])
                rec = dict(t=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), m=m["ticker"], S=s, ya=S.price(m, "yes_ask"), yb=S.price(m, "yes_bid"), ob_yes_bid=best(ob, "yes"), ob_no_bid=best(ob, "no"), K=m.get("floor_strike"), close=m["close_time"])
                with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
        except Exception as e: print("err", str(e)[:80])
        time.sleep(max(3 - (time.time() - t0), 0.5))
if __name__ == "__main__": run(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
