"""Dump tonight's open Kalshi NBA markets (game winner, spread, total, player points/rebounds/assists/3s) with bid/ask. Read-only public endpoints. Runs in Actions."""
import json, urllib.request, urllib.parse, time, datetime
B = "https://api.elections.kalshi.com/trade-api/v2"; UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
def get(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
        except Exception as e: err = e; time.sleep(2)
    print("fail", u[:120], str(err)[:80]); return {}
out = {}
for ser in ("KXNBAGAME", "KXNBASPREAD", "KXNBATOTAL", "KXNBAPTS", "KXNBAREB", "KXNBAAST", "KXNBA3PT", "KXNBASTL", "KXNBABLK"):
    cur = None; rows = []
    for _ in range(12):
        q = {"series_ticker": ser, "status": "open", "limit": 1000}
        if cur: q["cursor"] = cur
        j = get(B + "/markets?" + urllib.parse.urlencode(q)); ms = j.get("markets", []); 
        for m in ms: rows.append({k: m.get(k) for k in ("ticker", "event_ticker", "title", "subtitle", "yes_sub_title", "no_sub_title", "yes_bid", "yes_ask", "no_bid", "no_ask", "yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars", "last_price", "last_price_dollars", "volume", "volume_24h", "open_interest", "close_time", "expected_expiration_time", "floor_strike", "cap_strike", "strike_type")})
        cur = j.get("cursor")
        if not cur or not ms: break
    out[ser] = rows; print(ser, len(rows), (rows[0]["title"] if rows else ""))
out["_at"] = datetime.datetime.utcnow().isoformat() + "Z"
json.dump(out, open("data/nba_slate.json", "w"))
