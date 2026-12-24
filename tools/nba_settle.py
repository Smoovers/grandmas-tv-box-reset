"""Read Kalshi's own settlement (status/result) for tonight's NBA markets: every ticker in the props snapshot plus game/spread markets. Read-only public endpoint. Runs in Actions -> data/nba_settle.json"""
import json, urllib.request, urllib.parse, time, datetime
B = "https://api.elections.kalshi.com/trade-api/v2"; UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
        except Exception as e: err = e; time.sleep(1)
    return {"err": str(err)[:80]}
S = json.load(open("data/nba_props_snapshot_20261223.json")); tk = [r["ticker"] for r in S]
for f in ("data/nba_correct_rank_20261223.json", "data/nba_combined_rank_20261223.json"):
    try:
        for r in json.load(open(f)):
            if isinstance(r, dict) and r.get("ticker"): tk.append(r["ticker"])
    except Exception as e: print("skip", f, e)
K = json.load(open("data/nba_slate.json"))
for ser in ("KXNBAGAME", "KXNBASPREAD"): tk += [m["ticker"] for m in K.get(ser, [])]
tk = sorted(set(tk)); out = {}
for t in tk:
    m = get(f"{B}/markets/{t}").get("market", {})
    out[t] = {k: m.get(k) for k in ("status", "result", "settlement_value", "expiration_value", "close_time", "latest_expiration_time")}
from collections import Counter
print(len(tk), Counter((v.get("status"), v.get("result")) for v in out.values()))
json.dump({"_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "m": out}, open("data/nba_settle2.json", "w"))
