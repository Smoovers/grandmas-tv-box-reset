import sys, json
sys.path.insert(0, "wp"); sys.path.insert(0, ".")
import live_soccer as L
d = L.ls_get("live/soccer/0?locale=en") if False else None
j = L.ls_get("live/soccer/0?locale=en")
n = 0
for st in (j or {}).get("Stages", []):
    for e in st.get("Events", []):
        n += 1
        if n <= 6 or "Sporting" in json.dumps(e)[:300] or "Estoril" in json.dumps(e)[:300]:
            print(st.get("Cnm"), "|", e["T1"][0]["Nm"], e.get("Tr1"), "-", e.get("Tr2"), e["T2"][0]["Nm"], "| Eps=", repr(e.get("Eps")), "| Epr=", e.get("Epr"), "| Esd=", e.get("Esd"), "| keys=", sorted(k for k in e if k.startswith("E")))
print("events", n)
