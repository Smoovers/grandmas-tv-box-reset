"""Re-grade every issued soccer play as if TODAY's bot (tiers, 0.30 disagree guard, spread/ask limits, pregame-after-lineups, thesis exit) had run.
Replays soccer_log.jsonl polls. Approximations: LSHIFT league shift and lineup-rotation blocks are not applied (not in log); pregame entries evaluated at the last pregame poll (~lineups time)."""
import json, math
from datetime import datetime
S = json.load(open("soccer_state.json")); fee = lambda p: math.ceil(0.07 * p * (1 - p) * 100 - 1e-9) / 100
P = {}
for l in open("soccer_log.jsonl"):
    try: d = json.loads(l)
    except Exception: continue
    if d.get("sc") and d.get("sides"): P.setdefault(d["g"], []).append(d)
ts = lambda s: datetime.fromisoformat(s).timestamp()
def row(d, label):
    for r in d["sides"]:
        if r[0] == label and r[2] is not None and r[3] is not None: return r
def tier(kind, fair, mid, reds):
    if reds or "Draw" in "": return None
    if kind == "yes" and fair >= .65 and mid >= .60: return "WIN"
    if kind == "no" and fair >= .82 and mid >= .77: return "NOT-LOSE"
def would_enter(kind, label, d, r):
    fair, ask, bid = r[1], r[2], r[3]; mid = (ask + bid) / 2; reds = d.get("reds") or 0
    if "Draw" in label: return None
    if abs(fair - mid) > .30: return None
    if not (0.10 <= ask <= 0.93 and ask - bid <= 0.06 and reds <= 2): return None
    e = fair - ask - fee(ask); t = tier(kind, fair, mid, reds)
    need = .12 + (.04 if reds else 0)
    if (e >= need and ask <= .90) or (t and e >= .015): return t or "VALUE"
def outcome(c):
    h, a = map(int, P[c["game"]][-1]["sc"].split("-")); side = (c.get("settles_on") or "H")[0]
    w = (h > a) if side == "H" else (a > h); return int(w if c["kind"] == "yes" else not w)
rows = []
for c in S["closed"] + [dict(label="NO Bologna", game="ita.1:401874836", kind="no", t="2026-12-20T12:48:00+00:00", phase="live", ask=.57, fair=.75, n=3, settles_on="H", pnl=None)]:
    g = c["game"]; pl = P.get(g, []); o = None
    try: o = outcome(c)
    except Exception: pass
    if c["label"] == "NO Bologna": o = 0
    if not pl: print("no polls", c["label"]); continue
    pre = c["phase"] == "pregame"
    cands = [d for d in pl if d["ph"] == "pregame"][-1:] if pre else [d for d in pl if ts(d["t"]) <= ts(c["t"]) and d["ph"] == "live"][-1:]
    if not cands: cands = [d for d in pl if ts(d["t"]) <= ts(c["t"])][-1:]
    d0 = cands[0]; r0 = row(d0, c["label"]); ent = would_enter(c["kind"], c["label"], d0, r0) if r0 else None
    res = dict(label=c["label"], old=c["pnl"], o=o, ask=r0[2] if r0 else None, fair=r0[1] if r0 else None, ent=ent)
    if ent and r0:
        ask, entry_sc, entry_reds = r0[2], d0["sc"], d0.get("reds") or 0; streak = 0; out = None
        for d in pl:
            if ts(d["t"]) <= ts(d0["t"]) or d["ph"] != "live": continue
            r = row(d, c["label"]);
            if not r: continue
            changed = d["sc"] != entry_sc or (d.get("reds") or 0) != entry_reds
            bid = r[3]; net = bid - fee(bid)
            streak = streak + 1 if (changed and bid < ask and net >= r[1] - .02) else 0
            if streak >= 2: out = ("CUT", net - ask - fee(ask), f"sold {bid:.2f} min {d['min']}"); break
        res["new"] = out or ("HOLD", (o - ask - fee(ask)) if o is not None else None, "settle"); res["how"] = res["new"][2]
    rows.append(res)
for r in rows:
    nw = r.get("new"); print(f'{r["label"]:24} won {r["o"]} | old pnl {r["old"]} | new bot: ' + (f'{r["ent"]} @ {r["ask"]:.2f} (model {r["fair"]:.2f}) -> {nw[0]} {nw[1]:+.2f}/contract ({nw[2]})' if nw else f'NO TRADE (ask {r["ask"]}, model {r["fair"]})'))
tk = [r for r in rows if r.get("new")]
print("\nnew bot takes", len(tk), "of", len(rows), "| wins", sum(1 for r in tk if r["o"] == 1), "| pnl per 1 contract each", round(sum(r["new"][1] for r in tk), 2), "| cuts", sum(1 for r in tk if r["new"][0] == "CUT"))
sk = [r for r in rows if not r.get("new")]; print("skipped:", len(sk), "| of those, would have won:", sum(1 for r in sk if r["o"] == 1), "lost:", sum(1 for r in sk if r["o"] == 0))
import collections
S0 = {c["label"]: c for c in S["closed"]}
print("\nBY TIER (new bot): n, wins, pnl/contract")
bt = collections.defaultdict(list)
for r in tk: bt[r["ent"]].append(r)
for t, v in bt.items(): print(f"  {t}: n={len(v)} wins={sum(1 for r in v if r['o']==1)} pnl={sum(r['new'][1] for r in v):+.2f}  mean model {sum(r['fair'] for r in v)/len(v):.2f} mean ask {sum(r['ask'] for r in v)/len(v):.2f}")
old = sum(S0[r["label"]]["pnl"] / S0[r["label"]]["n"] for r in tk if r["label"] in S0 and S0[r["label"]].get("n"))
print("old bot, same picks, pnl per contract:", round(old, 2))
