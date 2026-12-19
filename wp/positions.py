"""READ-ONLY: list everything you hold on Kalshi right now (positions, resting orders, balance). Places no orders."""
import os, sys, json
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT)
import portfolio as P, scanner as S
if not P.configured(): print("no Kalshi key configured"); sys.exit(0)
try:
    b=P._get("/portfolio/balance"); print("balance:",json.dumps({k:v for k,v in b.items()})[:300])
except Exception as e: print("balance error:",str(e)[:120])
d=P._get("/portfolio/positions",{"limit":1000,"count_filter":"position"})
mp=d.get("market_positions",[]); print(f"open market positions: {len(mp)}")
for p in mp:
    t=p.get("ticker",""); 
    try: m=S.kalshi_market(t)
    except Exception as e: m={}
    m=m.get("market",m) if isinstance(m,dict) else {}
    print("-",t,"|",(m.get("title") or m.get("yes_sub_title") or "")[:110])
    print("   mine:",{k:p[k] for k in p if k not in("ticker",) and p[k] not in (None,0,"0","0.00","0.0000")})
    print("   market now: bid",m.get("yes_bid_dollars"),"ask",m.get("yes_ask_dollars"),"status",m.get("status"),"close",m.get("close_time"))
ev=d.get("event_positions",[]); print(f"event positions: {len(ev)}"); [print("  ",json.dumps(e)[:260]) for e in ev[:10]]
try:
    o=P._get("/portfolio/orders",{"status":"resting","limit":200}).get("orders",[]); print("resting orders:",len(o)); [print("  ",json.dumps(x)[:240]) for x in o[:10]]
except Exception as e: print("orders error:",str(e)[:100])
try:
    fl=P._get("/portfolio/fills",{"limit":30}).get("fills",[]); print("recent fills:",len(fl))
    for x in fl[:15]: print("  ",{k:x.get(k) for k in ("created_time","ticker","side","action","count","count_fp","yes_price_dollars","yes_price","no_price_dollars")})
except Exception as e: print("fills error:",str(e)[:100])
