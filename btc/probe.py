"""Probe: does Kalshi list 15-minute BTC markets, what do they look like, and which free BTC price feeds work from Actions?"""
import json, sys, os, time, urllib.request, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as S
def g(u):
    try: return S.get_json(u)
    except Exception as e: return f"ERR {str(e)[:100]}"
ks = g(S.KALSHI + "/series?" + urllib.parse.urlencode({"category": "Crypto"}))
if isinstance(ks, dict):
    for x in ks.get("series", []):
        t = x["ticker"]
        if "BTC" in t or "bitcoin" in x.get("title", "").lower(): print("SERIES", t, "|", x.get("title"), "|", x.get("frequency"))
else: print("series:", ks)
for ser in ("KXBTC15M", "KXBTCD", "KXBTC"):
    d = g(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": ser, "status": "open", "limit": 3}))
    print(ser, "open:", json.dumps(d)[:1400] if isinstance(d, dict) else d)
d = g(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "settled", "limit": 3}))
print("settled sample:", json.dumps(d)[:1800] if isinstance(d, dict) else d)
if isinstance(d, dict) and d.get("markets"):
    tk = d["markets"][0]["ticker"]; tr = g(S.KALSHI + "/markets/trades?" + urllib.parse.urlencode({"ticker": tk, "limit": 5})); print("trades sample:", json.dumps(tr)[:700])
for name, u in (("coinbase", "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=60"),
                ("kraken", "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1"),
                ("binance", "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=5"),
                ("binanceus", "https://api.binance.us/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=5"),
                ("bitstamp", "https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=60&limit=5"),
                ("coingecko", "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd")):
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "kalshi-scanner"}); r = urllib.request.urlopen(req, timeout=20).read().decode()
        print("FEED OK", name, r[:200])
    except Exception as e: print("FEED FAIL", name, str(e)[:80])
