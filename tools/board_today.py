import sys, os, json, math, time, urllib.request
sys.path.insert(0, "wp"); sys.path.insert(0, ".")
import live_soccer as L
S = L.S
B = L.LS_B
def ls(path):
    return L.ls_get(path)
print("=== LIVESCORE fixtures (Saudi + Turkey) ===")
fx = []
for day in ("20261220", "20261221"):
    for tz in ("0", "-8"):
        d = ls(f"date/soccer/{day}/{tz}")
        if not d: continue
        for st in d.get("Stages", []):
            cn = (st.get("Cnm") or "") + " " + (st.get("CompN") or "")
            if any(k in cn for k in ("Saudi", "Turkey", "Türkiye", "Turkiye")):
                for e in st.get("Events", []):
                    fx.append((day, tz, st.get("Cnm"), st.get("CompN"), e["T1"][0]["Nm"], e["T2"][0]["Nm"], e.get("Esd"), e.get("Eps"), e.get("Tr1"), e.get("Tr2")))
        if fx: break
seen = set()
for f in fx:
    k = f[4:7]
    if k in seen: continue
    seen.add(k); print(f)
print("count", len(seen))
print("=== KALSHI board (all soccer series; next 3 days) ===")
ev = L.kalshi_all()
for e in sorted(ev.values(), key=lambda e: e["date"]):
    if not (-1 <= (e["date"] - __import__("datetime").datetime.now(__import__("datetime").timezone.utc).date()).days <= 1): continue
    row = []
    for name, m in e["teams"]:
        row.append(f"{name}: ask {S.price(m,'yes_ask')} bid {S.price(m,'yes_bid')}")
    if e.get("tie"): row.append(f"Draw: ask {S.price(e['tie'],'yes_ask')} bid {S.price(e['tie'],'yes_bid')}")
    print(e["date"], " | ".join(row))
print("=== MODEL for Turkish Super Lig fixtures ===")
for f in seen:
    pass
for day, tz, cn, comp, h, a, esd, eps, t1, t2 in {x[4:7] and x for x in fx}:
    if "Turk" in (cn or "") or "Süper" in (comp or "") or "Super" in (comp or ""):
        rh, ra = L.rating("tr.1", h), L.rating("tr.1", a)
        if rh and ra:
            d = (rh + L.H - ra) / 400; l1, l2 = math.exp(L.a1 + L.c * d), math.exp(L.a2 - L.c * d); p = L.probs(l1, l2, 0, 0, 0)
            print(f"{h} v {a}: ratings {rh:.0f}/{ra:.0f}  H/D/A {p[0]:.0%}/{p[1]:.0%}/{p[2]:.0%}  not-lose H {p[0]+p[1]:.0%} A {p[2]+p[1]:.0%}")
        else: print(h, "v", a, "ratings missing", rh, ra)
