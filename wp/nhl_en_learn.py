"""NHL cycle 28 learn-the-game: empty-net goals, late comebacks, goal timing. Usage: nhl_en_learn.py <goals json>
Reg season 2024-25..2026-27 goal timelines (regulation + OT; SO excluded).
GUESSES written BEFORE running (2026-12-23 cycle 28):
 1. Empty-net goals are 6-9% of all goals.
 2. Trailing by 1 with the clock at 2:00 left in P3: trailer ties-or-wins in regulation ~12-14%; leader scores an empty-netter ~35% of those games.
 3. Trailing by 2 at 5:00 left: trailer ties in regulation ~8%.
 4. Goals per minute in P3 are ~5-10% higher than P1/P2 (excl. last 2 min).
 5. Power-play goals are ~20-24% of all goals.
 6. Of games tied after 60 min, home wins ~51% and the OT winner is decided in OT (not SO) ~55-65%.
 7. 1-goal leader at 2:00 wins ~91%, and the loss share is mostly regulation ties (not EN-related).
"""
import sys, json, math, numpy as np, pandas as pd
R = {int(k): v for k, v in json.load(open(sys.argv[1])).items() if v}
print("games", len(R)); 
def ci(k, n): p = k/n; return f"{p*100:.1f}% (n={n}, +/-{1.96*math.sqrt(max(p*(1-p),1e-9)/n)*100:.1f})"
allg = []; en = pp = tot = 0; rows = []
for g, v in R.items():
    gl = v["goals"]
    for x in gl:
        if x[1] == "SO": continue
        tot += 1
        if x[6] == "empty-net" or (x[5] and "empty" in str(x[5]).lower()): en += 1
        if x[5] == "pp": pp += 1
print("[1] goal modifiers seen:", pd.Series([x[6] for v in R.values() for x in v["goals"]]).value_counts(dropna=False).to_dict())
print("[1] strengths:", pd.Series([x[5] for v in R.values() for x in v["goals"]]).value_counts(dropna=False).to_dict())
print("[1] EN share", ci(en, tot), " [5] PP share", ci(pp, tot))
# snapshots at 2:00 and 5:00 left in P3 (T = 3480, 3300)
for nm, T in (("2min", 3480), ("5min", 3300), ("10min", 3000)):
    res = {}
    for g, v in R.items():
        gl = [x for x in v["goals"] if x[1] == "REG"]
        h = a = 0
        for pn, pt, s, hs, as_, st, mod, tm in gl:
            if (pn-1)*1200+s <= T: h, a = hs, as_
        fh = fa = 0
        for pn, pt, s, hs, as_, st, mod, tm in gl: fh, fa = hs, as_
        sd = h - a; lead = abs(sd)
        if lead == 0 or lead > 3: continue
        # post-snapshot goals
        post = [x for x in gl if (x[0]-1)*1200+x[2] > T]
        # leader side
        lead_home = sd > 0
        tied_or_won = (fh - fa) * (1 if not lead_home else -1) >= 0   # trailer ties or wins in regulation
        ens = 0
        for pn, pt, s, hs, as_, st, mod, tm in post:
            if mod == "empty-net": ens += 1
        # EN goal by leader: any empty-net goal in post (EN goals are scored against the team with goalie pulled, almost always trailer)
        d = res.setdefault(lead, dict(n=0, tie=0, en=0, comeback_win=0))
        d["n"] += 1; d["tie"] += tied_or_won; d["en"] += ens > 0
        d["comeback_win"] += ((fh-fa)*(-1 if lead_home else 1)) > 0
    for k, d in sorted(res.items()):
        print(f"[{nm}] lead {k}: n={d['n']} trailer ties-or-wins in reg {ci(d['tie'], d['n'])}; trailer wins in reg {ci(d['comeback_win'], d['n'])}; EN goal after {ci(d['en'], d['n'])}")
# [4] goal rate per minute by period (reg), excl last 2 min
cnt = {1: 0, 2: 0, 3: 0}; last2 = 0; ng = len(R)
for g, v in R.items():
    for pn, pt, s, hs, as_, st, mod, tm in v["goals"]:
        if pt == "REG":
            if pn == 3 and s >= 1080: last2 += 1
            else: cnt[pn] += 1
print("[4] goals/game/min: P1 %.4f P2 %.4f P3(first 18m)->%.4f  last-2min %.4f (per min)" % (cnt[1]/ng/20, cnt[2]/ng/20, cnt[3]/ng/18, last2/ng/2))
# [6] tied after reg
t = [(v, g) for g, v in R.items() if v["goals"] is not None]
tied = [v for v in R.values() if v["hs"] == v["as_"] or v["last"] in ("OT", "SO")]
ties = [v for v in R.values() if v["last"] in ("OT", "SO")]
ot = [v for v in ties if v["last"] == "OT"]; hw = [v for v in ties if v["hs"] > v["as_"]]
print("[6] tied after 60:", len(ties), "decided in OT", ci(len(ot), len(ties)), "home win", ci(len(hw), len(ties)))
