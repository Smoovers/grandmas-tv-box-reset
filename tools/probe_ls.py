import urllib.request, json
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept": "application/json"}
def g(u):
    try: return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=25).read())
    except Exception as e: print("ERR", u, str(e)[:100]); return None
B = "https://prod-public-api.livescore.com/v1/api/app"
live = g(f"{B}/live/soccer/0?locale=en"); evs = []
for st in (live or {}).get("Stages", []):
    for e in st.get("Events", []): evs.append((st.get("CompN"), e))
print("live events:", len(evs))
for comp, e in evs[:40]: print(comp, "|", e["T1"][0]["Nm"], e.get("Tr1"), "-", e.get("Tr2"), e["T2"][0]["Nm"], "| Eps:", e.get("Eps"), "| Eid", e["Eid"])
want = [e for c, e in evs if any(k in (e["T1"][0]["Nm"] + e["T2"][0]["Nm"]) for k in ("Atalanta", "Napoli"))] or [e for c, e in evs[:1]]
print("keys of an event:", sorted(evs[0][1].keys()) if evs else None)
for e in want[:1]:
    eid = e["Eid"]
    for path in (f"statistics/soccer/{eid}", f"scoreboard/soccer/{eid}", f"incidents/soccer/{eid}", f"lineups/soccer/{eid}"):
        d = g(f"{B}/{path}?locale=en")
        print("\n==", path, "->", (json.dumps(d)[:1800] if d else None))
