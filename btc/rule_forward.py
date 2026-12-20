"""PRE-REGISTERED forward test (paper, read-only). Written 2026-12-20 before any forward data. Rules are fixed; no tuning allowed on this data.
Candidates found in the historical late-window study (btc/late_results.json) and the 100k search (both pointed at 'NO late in the window'):
  RULE_A: minute 10 of the window, buy NO when NO ask is 0.05-0.15  (hist hold ROI +22% / +14%, n=186/133)
  RULE_B: minute 9,  buy NO when NO ask is 0.70-0.85               (hist +2% / +4%)
Also logs EVERY minute 8-13 snapshot (both sides) so the full historical table can be re-checked on new data. Each trade = 1 paper contract, taker, fee included. Settles from Kalshi's result."""
import os, sys, json, math, time, urllib.parse
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import scanner as S
LOG = os.path.join(ROOT, "btc_rule_log.jsonl"); ST = os.path.join(ROOT, "btc_rule_state.json")
def fee(p): return math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100
RULES = {"A": dict(minute=10, lo=0.05, hi=0.15), "B": dict(minute=9, lo=0.70, hi=0.85)}
def best(ob, side):
    o = ob.get("orderbook_fp") or ob.get("orderbook") or {}; a = o.get(side) or o.get(side + "_dollars")
    try: return max(float(x[0]) for x in a) if a else None
    except Exception: return None
def run(minutes):
    st = json.load(open(ST)) if os.path.exists(ST) else {"open": {}, "closed": [], "snap": {}}; end = time.time() + minutes * 60
    while time.time() < end:
        t0 = time.time(); now = datetime.now(timezone.utc)
        try: d = S.get_json(S.KALSHI + "/markets?" + urllib.parse.urlencode({"series_ticker": "KXBTC15M", "status": "open", "limit": 5}))
        except Exception as e: print("err", str(e)[:60]); d = None; time.sleep(5)
        for m in (d or {}).get("markets", []):
            o, c = S.parse_time(m["open_time"]), S.parse_time(m["close_time"])
            if not (o <= now < c): continue
            mi = int((now - o).total_seconds() // 60); tk = m["ticker"]; ya, yb = S.price(m, "yes_ask"), S.price(m, "yes_bid")
            if ya is None or yb is None or not (8 <= mi <= 13): continue
            key = f"{tk}|{mi}"
            if key in st["snap"]: continue
            st["snap"][key] = 1; na_rest = round(1 - yb, 2)
            try: ob = S.get_json(S.KALSHI + f"/markets/{tk}/orderbook"); oyb, onb = best(ob, "yes"), best(ob, "no")
            except Exception: oyb = onb = None
            if oyb is None or onb is None: continue
            na = round(1 - oyb, 2); ya_o = round(1 - onb, 2)          # REAL NO ask = 1 - best yes bid (REST quotes proved stale: see EXPERIMENT_LOG)
            with open(LOG, "a") as f: f.write(json.dumps(dict(t=now.isoformat(timespec="seconds"), tk=tk, min=mi, ya_rest=ya, yb_rest=yb, na_rest=na_rest, ya=ya_o, yb=oyb, na=na)) + "\n")
            for rn, r in RULES.items():
                if mi == r["minute"] and r["lo"] <= na < r["hi"] and f"{rn}|{tk}" not in st["open"]:
                    st["open"][f"{rn}|{tk}"] = dict(rule=rn, tk=tk, min=mi, cost=na, fee=fee(na), t=now.isoformat(timespec="seconds"), close=m["close_time"]); print("PAPER", rn, tk, na)
        for k, p in list(st["open"].items()):                      # settle
            if now > S.parse_time(p["close"]):
                try: mm = S.get_json(S.KALSHI + "/markets/" + p["tk"]).get("market", {})
                except Exception: continue
                if mm.get("result") in ("yes", "no"):
                    win = mm["result"] == "no"; p["pnl"] = round((1 if win else 0) - p["cost"] - p["fee"], 3); p["result"] = mm["result"]; st["closed"].append(p); del st["open"][k]; print("SETTLED", k, p["pnl"])
        if len(st["snap"]) > 4000: st["snap"] = dict(list(st["snap"].items())[-1000:])
        json.dump(st, open(ST, "w"), indent=1)
        time.sleep(max(10 - (time.time() - t0), 1))
if __name__ == "__main__": run(float(sys.argv[1]) if len(sys.argv) > 1 else 170)
