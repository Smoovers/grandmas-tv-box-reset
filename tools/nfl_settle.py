"""Read Kalshi's own settlement for every market of one NFL game (data/nfl_hou_phi.json). Read-only public endpoint. Writes data/nfl_settle_HOUPHI.json"""
import json, urllib.request, time, datetime
from collections import Counter
B = "https://api.elections.kalshi.com/trade-api/v2"; UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
        except Exception as e: err = e; time.sleep(1)
    return {"err": str(err)[:80]}
K = json.load(open("data/nfl_hou_phi.json")); tk = sorted({r["ticker"] for s, v in K.items() if isinstance(v, list) for r in v if isinstance(r, dict) and r.get("ticker")}); out = {}
for t in tk:
    m = get(f"{B}/markets/{t}").get("market", {}); out[t] = {k: m.get(k) for k in ("status", "result", "yes_sub_title", "expiration_value")}
print(len(tk), Counter((v.get("status"), v.get("result")) for v in out.values()))
json.dump({"_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "m": out}, open("data/nfl_settle_HOUPHI.json", "w"))
