import json, urllib.request
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept": "application/json"}
j = json.load(urllib.request.urlopen(urllib.request.Request("https://prod-public-api.livescore.com/v1/api/app/live/soccer/0?locale=en", headers=UA), timeout=30))
n = 0
for st in j.get("Stages", []):
    for e in st.get("Events", []):
        n += 1
        s = json.dumps(e)
        if n <= 4 or "Sporting" in s[:400] or "Estoril" in s[:400]:
            print(st.get("Cnm"), "|", e["T1"][0]["Nm"], e.get("Tr1"), "-", e.get("Tr2"), e["T2"][0]["Nm"], "| Eps=", repr(e.get("Eps")), "| Epr=", e.get("Epr"), "| Esd=", e.get("Esd"), "| keys=", sorted(k for k in e if k.startswith("E")))
print("events", n)
