"""Collect this season's UEFA club competition results from Livescore's date feed. Writes data/uefa_raw.json."""
import sys, json, datetime as dt, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "wp"); sys.path.insert(0, ".")
import live_soccer as L
start = dt.date(2026, 7, 1); end = dt.date.today()
days = [start + dt.timedelta(d) for d in range((end - start).days + 1)]
def get(d):
    for _ in range(3):
        try:
            j = L.ls_get(f"date/soccer/{d:%Y%m%d}/0")
            if j is not None: return d, j
        except Exception: pass
    return d, None
rows, comps = [], collections.Counter()
KW = ("champions league", "europa league", "conference league")
with ThreadPoolExecutor(8) as ex:
    for d, j in ex.map(get, days):
        if j is None: continue
        for st in j.get("Stages", []):
            cn = (st.get("CompN") or "") + " " + (st.get("Snm") or ""); cnm = st.get("Cnm") or ""
            if not any(k in cn.lower() for k in KW) or "women" in cn.lower() or "u19" in cn.lower() or "youth" in cn.lower(): continue
            comps[(cnm, st.get("CompN"), st.get("Snm"))] += 1
            for e in st.get("Events", []):
                rows.append([f"{d:%Y-%m-%d}", st.get("CompN"), st.get("Snm"), e["T1"][0]["Nm"], e["T2"][0]["Nm"], e.get("Tr1"), e.get("Tr2"), e.get("Eps")])
print("rows", len(rows)); [print(k, v) for k, v in comps.most_common(25)]
json.dump(rows, open("data/uefa_raw.json", "w"))
