"""Grade every paper play the bot has issued (soccer_state closed + Bologna/NFL from issues + BTC rule). Run: python3 -I wp/grade_plays.py
Accuracy = did the contract the bot bought actually win, vs the probability the model (fair) and the market (ask) gave it. Brier/log loss, hit rate, hold-to-settle PnL vs PnL as taken."""
import json, math
S = json.load(open("soccer_state.json"))
last = {}
for l in open("soccer_log.jsonl"):
    try: d = json.loads(l)
    except Exception: continue
    if d.get("sc") and d.get("min", 0) >= 85: last[d["g"]] = d["sc"]
def outcome(c):
    sc = last.get(c["game"]) or c.get("final"); h, a = map(int, sc.split("-"))
    side = c["settles_on"][0] if c.get("settles_on") and c["settles_on"][0] in "HA" else ("H" if c["ticker"] else "H")
    win_team = (h > a) if side == "H" else (a > h)
    return int(win_team if c["kind"] == "yes" else not win_team), sc
rows = []
for c in S["closed"]:
    o, sc = outcome(c); n = c.get("n", 1); fee = c.get("fee", 0.02)
    rows.append(dict(label=c["label"], phase=c["phase"], tier=c.get("tier") or "old", ask=c["ask"], fair=c["fair"], anch=c.get("anchored_fair"), o=o, sc=sc, n=n,
                     taken=c["pnl"], hold=round(n * (o - c["ask"] - fee), 2), cut=str(c["exit"]).startswith("sold")))
rows.append(dict(label="NO Bologna (issue #4)", phase="live", tier="old", ask=0.57, fair=0.75, anch=None, o=0, sc="1-3", n=3, taken=None, hold=round(3*(0-0.57-0.02),2), cut=None))
def br(rs, k): rs = [r for r in rs if r["o"] is not None and r[k] is not None]; return sum((r[k] - r["o"]) ** 2 for r in rs) / len(rs), len(rs)
def ll(rs, k): rs = [r for r in rs if r["o"] is not None and r[k] is not None]; return -sum(r["o"] * math.log(max(r[k], .01)) + (1 - r["o"]) * math.log(max(1 - r[k], .01)) for r in rs) / len(rs)
for r in rows: print(f'{r["label"]:26} {r["phase"]:8} {r["tier"]:9} ask {r["ask"]:.2f} model {r["fair"]:.2f} won {r["o"]} final {r["sc"]} | taken {r["taken"]} hold {r["hold"]}')
for name, rs in (("ALL", rows), ("tiered (new rules)", [r for r in rows if r["tier"] != "old"]), ("old pre-tier", [r for r in rows if r["tier"] == "old"])):
    g = [r for r in rs if r["o"] is not None]
    if not g: continue
    print(f"\n{name}: n={len(g)} hit {sum(r['o'] for r in g)/len(g):.3f} | mean ask {sum(r['ask'] for r in g)/len(g):.3f} mean model {sum(r['fair'] for r in g)/len(g):.3f}")
    print(f"  Brier model {br(g,'fair')[0]:.3f} market(ask) {br(g,'ask')[0]:.3f} | logloss model {ll(g,'fair'):.3f} market {ll(g,'ask'):.3f}")
    t = [r["taken"] for r in g if r["taken"] is not None]; h = [r["hold"] for r in g if r["hold"] is not None]
    print(f"  PnL as taken {sum(t):+.2f} | if every one held to settle {sum(h):+.2f}")
