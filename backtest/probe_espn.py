import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as S
B="https://site.api.espn.com/apis/site/v2/sports"
def show(name, path, date):
    try:
        sb=S.get_json(f"{B}/{path}/scoreboard?dates={date}"); ev=[e for e in sb.get("events",[]) if e["status"]["type"].get("state")=="post"]
        print(f"== {name} {date}: {len(sb.get('events',[]))} events, {len(ev)} finished")
        if not ev: return
        e=ev[0]; print(" game:",e["name"],e["id"]); su=S.get_json(f"{B}/{path}/summary?event={e['id']}")
        print(" summary keys:",sorted(su.keys()))
        for k in ("plays","keyEvents","commentary"):
            v=su.get(k)
            if v: print(f" {k}: {len(v)} items; first:",json.dumps(v[0])[:420]); print(f" {k} last:",json.dumps(v[-1])[:300])
    except Exception as ex: print("ERR",name,ex)
show("NHL","hockey/nhl","20261216"); show("EPL","soccer/eng.1","20261213"); show("LaLiga","soccer/esp.1","20261213"); show("NHL2","hockey/nhl","20261214")
