import json, sys, os, time, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as S
from datetime import datetime, timezone, timedelta
def g(u):
    for i in range(4):
        try: time.sleep(0.2); return S.get_json(u)
        except Exception as e:
            err = str(e)[:100]; time.sleep(2 + i)
    return "ERR " + err
d = g(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "settled", "limit": 2}))
m = d["markets"][1]; tk = m["ticker"]; print("market", tk, m["open_time"], m["close_time"], "strike", m["floor_strike"], "result", m["result"], "exp", m.get("expiration_value"))
ct = int(datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp()); ot = int(datetime.fromisoformat(m["open_time"].replace("Z", "+00:00")).timestamp())
for u in (f"/series/KXBTC15M/markets/{tk}/candlesticks?start_ts={ot-900}&end_ts={ct}&period_interval=1",):
    c = g(S.KALSHI + u); print("CANDLES", json.dumps(c)[:1500])
# how far back do settled markets go?
for days in (30, 90, 180, 365):
    ts = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    q = g(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "settled", "limit": 1, "min_close_ts": ts, "max_close_ts": ts + 3600}))
    print("settled near", days, "days ago:", (len(q["markets"]) if isinstance(q, dict) else q), (q["markets"][0]["close_time"] if isinstance(q, dict) and q["markets"] else ""))
