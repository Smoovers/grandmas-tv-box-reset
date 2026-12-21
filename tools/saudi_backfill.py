"""Backfill Saudi results from Livescore's date feed (works from Actions only). Writes data/saudi_raw.json."""
import sys, json, datetime as dt, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "wp"); sys.path.insert(0, ".")
import live_soccer as L
start = dt.date(int(sys.argv[1]) if len(sys.argv) > 1 else 2020, 7, 1); end = dt.date.today()
days = [start + dt.timedelta(d) for d in range((end - start).days + 1)]
def get(d):
    for _ in range(3):
        try:
            j = L.ls_get(f"date/soccer/{d:%Y%m%d}/0")
            if j is not None: return d, j
        except Exception: pass
    return d, None
rows, comps, miss = [], collections.Counter(), 0
with ThreadPoolExecutor(8) as ex:
    for d, j in ex.map(get, days):
        if j is None: miss += 1; continue
        for st in j.get("Stages", []):
            if "Saudi" not in (st.get("Cnm") or ""): continue
            comps[st.get("CompN") or st.get("Snm")] += 1
            for e in st.get("Events", []):
                rows.append([f"{d:%Y-%m-%d}", st.get("CompN") or st.get("Snm"), e["T1"][0]["Nm"], e["T2"][0]["Nm"], e.get("Tr1"), e.get("Tr2"), e.get("Eps"), e.get("Esd")])
print("days", len(days), "missed", miss, "rows", len(rows)); print(comps.most_common(20))
json.dump(rows, open("data/saudi_raw.json", "w"))
