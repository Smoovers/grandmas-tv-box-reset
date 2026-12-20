"""Build NHL + soccer December timelines from ESPN finished-game detail (runs on Actions). Models never saw these games."""
import os, sys, re, json, math, csv, time
from datetime import datetime, timedelta, timezone
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); sys.path.insert(0,ROOT)
import scanner as S
import numpy as np, pandas as pd, joblib, difflib, unicodedata
from scipy.stats import poisson
B="https://site.api.espn.com/apis/site/v2/sports"
WS=os.environ.get("WIN_START","2026-12-01"); WD=int(os.environ.get("WIN_DAYS","20")); SUF=os.environ.get("SUF","")
DAYS=[(datetime.strptime(WS,"%Y-%m-%d")+timedelta(days=i)).strftime("%Y%m%d") for i in range(0,WD)]
def get(u):
    for i in range(4):
        try: time.sleep(0.15); return S.get_json(u)
        except Exception as e:
            if i==3: print("  fail",u[-70:],str(e)[:60]); return None
            time.sleep(1+i)
def wc(s): return datetime.fromisoformat(s.replace("Z","+00:00"))
def names(su):
    comp=su["header"]["competitions"][0]; d={c["homeAway"]:c for c in comp["competitors"]}
    return d["home"]["team"]["displayName"],d["away"]["team"]["displayName"],d["home"],d["away"]
# ------------------------------------------------------------------ NHL
def nhl():
    M=joblib.load(os.path.join(ROOT,"wp","nhl_wp.joblib")); model,feats=M["model"],M["feats"]; G=[]; T=[]
    for day in DAYS:
        sb=get(f"{B}/hockey/nhl/scoreboard?dates={day}")
        for e in (sb or {}).get("events",[]):
            if e["status"]["type"].get("state")!="post": continue
            su=get(f"{B}/hockey/nhl/summary?event={e['id']}")
            if not su or not su.get("plays"): continue
            hn,an,hc,ac=names(su); rows=[]
            for p in su["plays"]:
                if not p.get("wallclock") or p.get("homeScore") is None: continue
                per=int(p["period"]["number"])
                if per<3: continue                                    # NHL scanned in 3rd period / OT only
                el=p["clock"]["displayValue"]; mm,ss=(el.split(":")+["0"])[:2]; elapsed=int(mm)*60+int(float(ss))
                sec=0 if per>3 else max(1200-elapsed,0); sd=p["homeScore"]-p["awayScore"]
                rows.append(dict(sd=sd,sec=sec,ot=int(per>3),sk_diff=0,period=min(per,5),sd_sqrt=sd/math.sqrt(sec+60),t=p["wallclock"]))
            if not rows: continue
            df=pd.DataFrame(rows); pH=model.predict_proba(df[feats])[:,1]
            hw=bool(hc.get("winner")); aw=bool(ac.get("winner")); res="H" if hw else "A" if aw else None
            if res is None: continue
            gid="nhl_"+e["id"]; G.append((gid,e["date"][:10],hn,an,res))
            for t,p in zip(df.t,pH): T.append((gid,t,round(float(p),4),round(1-float(p),4)))
    print("NHL games with timelines:",len(G)); return G,T
# ------------------------------------------------------------------ soccer
SL={"eng.1":"en.1","esp.1":"es.1","ger.1":"de.1","ita.1":"it.1","fra.1":"fr.1","ned.1":"nl.1","por.1":"pt.1","tur.1":"tr.1","sco.1":"sco.1","bel.1":"be.1","gre.1":"gr.1"}
STOP={"fc","cf","afc","ac","as","ssc","sc","fk","sv","vfl","vfb","tsg","fsv","1","cd","ud","rcd","real","club","de","calcio","ss","us","sd","rc","og","aj","if","bk","sk","kv","krc","kaa","ksc","rsc"}
def norm(s):
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower(); s=re.sub(r"[^a-z0-9 ]"," ",s); t=[w for w in s.split() if w not in STOP]; return " ".join(t) if t else s.strip()
def soccer():
    M=json.load(open(os.path.join(ROOT,"wp","soccer_model.json"))); a1,a2,c,H,F,elo=M["a1"],M["a2"],M["c"],M["H"],M["F"],M["elo"]
    teams={}
    for k in elo: lg,n=k.split("|",1); teams.setdefault(lg,{})[norm(n)]=k
    def rating(lg,name):
        t=teams.get(lg,{}); m=difflib.get_close_matches(norm(name),list(t),n=1,cutoff=0.6); return elo[t[m[0]]] if m else 1470.0
    def probs(l1,l2,minute,g1,g2):
        m=int(min(max(minute,0),90)); f=1.0 if m<=0 else 1-F[m-1]; k=np.arange(13); M2=np.outer(poisson.pmf(k,l1*f),poisson.pmf(k,l2*f)); d=(g1-g2)+k[:,None]-k[None,:]
        return float(M2[d>0].sum()),float(M2[d==0].sum()),float(M2[d<0].sum())
    G=[];T=[]
    for slug,lg in SL.items():
        for day in DAYS:
            sb=get(f"{B}/soccer/{slug}/scoreboard?dates={day}")
            for e in (sb or {}).get("events",[]):
                if e["status"]["type"].get("state")!="post": continue
                su=get(f"{B}/soccer/{slug}/summary?event={e['id']}")
                if not su or not su.get("keyEvents"): continue
                hn,an,hc,ac=names(su); ev=[k for k in su["keyEvents"] if k.get("wallclock")]; ev.sort(key=lambda k:k["wallclock"])
                if not ev: continue
                d=(rating(lg,hn)+H-rating(lg,an))/400; l1,l2=math.exp(a1+c*d),math.exp(a2-c*d)
                # score changes at goal events; minute from last clock-bearing event
                score=[(wc(ev[0]["wallclock"]),0,0)]; gh=ga=0
                for k in ev:
                    if not k.get("scoringPlay"): continue
                    m=re.findall(r"([^\d,.]+?)\s(\d+),\s+([^\d,.]+?)\s(\d+)\.",k.get("text",""))
                    if m:
                        t1,n1,t2,n2=m[-1]
                        if S.name_match(t1.strip(),hn) or S.name_match(hn,t1.strip()): gh,ga=int(n1),int(n2)
                        else: gh,ga=int(n2),int(n1)
                    else: gh+=1                                   # fallback; rarely used
                    score.append((wc(k["wallclock"]),gh,ga))
                t0=wc(ev[0]["wallclock"]); t1=wc(ev[-1]["wallclock"]); t=t0; pts=[]
                while t<=t1:
                    last=[k for k in ev if wc(k["wallclock"])<=t][-1]; txt=(last["type"].get("text","")+" "+last.get("text","")).lower(); cv=float(last["clock"].get("value") or 0)/60
                    if "halftime" in txt or "half time" in txt: minute=45
                    elif "end regular time" in txt or "match ends" in txt: minute=90
                    else: minute=min(cv+(t-wc(last["wallclock"])).total_seconds()/60, 50 if last.get("period",{}).get("number")==1 else 95)
                    sc=[s for s in score if s[0]<=t][-1]; pH,pD,pA=probs(l1,l2,minute,sc[1],sc[2]); pts.append((t,pH,pA)); t+=timedelta(seconds=60)
                fin=score[-1]; res="H" if fin[1]>fin[2] else "A" if fin[2]>fin[1] else "D"
                gid=f"soc_{e['id']}"; G.append((gid,e["date"][:10],hn,an,res))
                for t,pH,pA in pts: T.append((gid,t.isoformat().replace("+00:00","Z"),round(pH,4),round(pA,4)))
    print("soccer matches with timelines:",len(G)); return G,T
def dump(name,G,T):
    with open(os.path.join(HERE,f"{name}_games{SUF}.csv"),"w",newline="") as f: w=csv.writer(f); w.writerow(["game_id","date","home_name","away_name","res"]); w.writerows(G)
    with open(os.path.join(HERE,f"{name}_timeline{SUF}.csv"),"w",newline="") as f: w=csv.writer(f); w.writerow(["game_id","t","pH","pA"]); w.writerows(T)
if __name__=="__main__":
    for nm,fn in (("nhl",nhl),("soccer",soccer)):
        try: G,T=fn(); dump(nm,G,T)
        except Exception as ex: import traceback; traceback.print_exc(); print("FAILED",nm,ex)
