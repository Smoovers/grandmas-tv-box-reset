"""Read soccer_state.json + soccer_log.jsonl and print: picks, result, closing-line value and markouts (does the market move toward our side?)."""
import json, os, sys
from datetime import datetime
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
st = json.load(open(os.path.join(R, "soccer_state.json"))); log = [json.loads(l) for l in open(os.path.join(R, "soccer_log.jsonl"))]
def t(s): return datetime.fromisoformat(s)
def mid_of(rec, label):
    for r in rec["sides"]:
        if r[0] == label and r[2] is not None and r[3] is not None: return (r[2] + r[3]) / 2
picks = list(st["open"].values()) + st["closed"]
print(f"paper bank ${st['bank']:.2f}  picks {len(picks)}  samples {st['samples']}")
for p in picks:
    g = [r for r in log if r["g"] == p["game"]]; t0 = t(p["t"]); entry = (p["ask"] + p["bid_at_entry"]) / 2
    def after(sec):
        c = [r for r in g if (t(r["t"]) - t0).total_seconds() >= sec]; return mid_of(c[0], p["label"]) if c else None
    close = None
    if p.get("kick"):
        k = t(p["kick"].replace("Z", "+00:00")); c = [r for r in g if t(r["t"]) <= k]; close = mid_of(c[-1], p["label"]) if c else None
    fm = lambda x: "n/a" if x is None else f"{(x-entry)*100:+.1f}"
    print(f"{p['label']} [{p['phase']}] ask {p['ask']:.2f} model {p['fair']:.0%} anchored {p.get('anchored_fair','?')}: markout +10m {fm(after(600))}, +30m {fm(after(1800))}, +60m {fm(after(3600))}, at kickoff {fm(close)} pts; result {p.get('result','open')} {p.get('pnl','')}")
print("Positive markout = the market moved toward our side after we bought (good sign). Needs hundreds of picks to mean anything.")
