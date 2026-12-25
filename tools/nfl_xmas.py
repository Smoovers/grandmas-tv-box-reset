"""List Kalshi NFL series and dump open markets for the 12-25 games from every KXNFL* series. Read-only. -> data/nfl_xmas.json"""
import json, urllib.request, urllib.parse, time, datetime
B = "https://api.elections.kalshi.com/trade-api/v2"; UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
        except Exception as e: err = e; time.sleep(1)
    return {"err": str(err)[:80]}
ser = []
for q in ({"category": "Sports"}, {}):
    j = get(B + "/series?" + urllib.parse.urlencode(q)); ser += [s["ticker"] for s in j.get("series", []) if s.get("ticker", "").startswith("KXNFL") or s.get("ticker", "").startswith("KXNFLG")]
ser = sorted(set(ser)); print(len(ser), ser[:80])
out = {"_series": ser}
for s in ser:
    cur = None; rows = []
    for _ in range(6):
        q = {"series_ticker": s, "status": "open", "limit": 1000}
        if cur: q["cursor"] = cur
        j = get(B + "/markets?" + urllib.parse.urlencode(q)); ms = j.get("markets", [])
        rows += [{k: m.get(k) for k in ("ticker", "event_ticker", "title", "subtitle", "yes_sub_title", "yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars", "volume")} for m in ms if any(g in m.get("event_ticker", "") for g in ("GBCHI", "BUFDEN", "LARSEA"))]
        cur = j.get("cursor")
        if not cur or not ms: break
    if rows: out[s] = rows; print(s, len(rows), rows[0]["title"][:70])
out["_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(out, open("data/nfl_xmas.json", "w"))
