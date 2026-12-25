"""8:15 AM full ranked list. est=.2 model+.8 mid (props), TD=model shown separately as est same blend, ML=book fair (board.md), alt lines=mid. Every row that passes the rules."""
import json,re,math,pandas as pd
pd.set_option("display.width",220);pd.set_option("display.max_rows",400)
fee=lambda p: math.ceil(.07*p*(1-p)*100-1e-9)/100
N=json.load(open("data/nba_slate.json"));X=json.load(open("data/nfl_xmas.json"));print(N["_at"],X["_at"])
px={m["ticker"]:m for D in(N,X) for v in D.values() if isinstance(v,list) for m in v if isinstance(m,dict) and "ticker" in m}
O=pd.DataFrame(json.load(open("data/xmas_scored.json")));old=O[O.side=="YES"].drop_duplicates("t");SK={"Colston Loveland":"returning, snap limit","Stephen Curry":"questionable","Draymond Green":"probable/returning","LeBron James":"probable","Donte DiVincenzo":"q","Jonathan Kuminga":"q","Adem Bona":"probable","Zavier Scott":"q"}
rows=[];mv=[]
for r in old.to_dict("records"):
    m=px.get(r["t"]);
    if not m or not m.get("yes_ask_dollars"): continue
    b,a=float(m["yes_bid_dollars"]),float(m["yes_ask_dollars"]);mid=(a+b)/2;om=(r["ya"]+r["yb"])/2
    if a<=0 or b<=0: continue
    if abs(mid-om)>=.05 and r["ya"]-r["yb"]<.05 and a-b<.05: mv.append((r["player"],r["stat"],r["line"],round(om,2),round(mid,2)))
    if a-b>.045: continue
    why=SK.get(r["player"]) or ("returning" if r["flag"] else "") or ("Lakers role change" if r["team"]=="LAL" else "") or ("Adams out" if r["team"]=="LA" and r["stat"] in("receptions","receiving_yards","TD") and "pass" not in str(r["line"]) else "")
    if r["stat"]=="TD" and "1+ TD"==r["line"] and r["player"] in("Josh Allen","Bo Nix","Caleb Williams","Jordan Love","Sam Darnold"): why="QB not modelled"
    for s in("YES","NO"):
        k=a if s=="YES" else 1-b;f=lambda p:p if s=="YES" else 1-p;pm,pp=f(r["pm"]),f(r["pp"]);q=f(mid)
        rows.append(dict(kind="TD" if r["stat"]=="TD" else "prop",g=r["g"],player=r["player"],stat=r["stat"],line=r["line"],side=s,ask=round(k,2),model=round(pm,2),plain=round(pp,2),est=round(.2*pm+.8*q,3),gap=round(100*(pm-q)),edge=round(100*(.2*pm+.8*q-k-fee(k)),1),why=why,t=r["t"],old=round(f(om),2)))
R=pd.DataFrame(rows);R["pass"]=(R.why=="")&R.gap.between(1,15)&(R.plain>=R.ask-.03)&(R.edge>=-1.0)&R.ask.between(.25,.92)
P=R[R["pass"]].sort_values(["edge","est"],ascending=False).drop_duplicates(["player","stat"]).sort_values("est",ascending=False)
print(P[["kind","g","player","stat","line","side","ask","old","model","est","gap","edge"]].to_string(index=False));P.to_json("data/final_20261225.json",orient="records")
print("MOVED",len(mv));[print("  ",*z) for z in sorted(mv,key=lambda z:-abs(z[4]-z[3]))[:40]]
for w in json.load(open("data/picks_20261225.json")):
    m=px.get(w["ticker"]);b,a=float(m["yes_bid_dollars"]),float(m["yes_ask_dollars"]);print(w["list"],w["player"],w["stat"],w["line"],w["side"],"was",w["ask"],"now",round(a if w["side"]=="YES" else 1-b,2))
G={}
for D,k in((N,("KXNBAGAME","KXNBASPREAD","KXNBATOTAL")),(X,("KXNFLGAME","KXNFLSPREAD","KXNFLTOTAL"))):
    for ser in k:
        for m in D[ser]:
            if "26DEC25" not in m["event_ticker"] or not m.get("yes_ask_dollars"): continue
            b,a=float(m["yes_bid_dollars"]),float(m["yes_ask_dollars"]);g=m["event_ticker"].split("-")[1][7:]
            for s,c,q in(("YES",a,(a+b)/2),("NO",1-b,1-(a+b)/2)):
                if ser.endswith("GAME") and s=="NO": continue
                G.setdefault((g,ser[5:]),[]).append((abs(q-.75),m["yes_sub_title"],s,round(c,2),round(q,3),round(100*(q-c-fee(c)),1),m["ticker"]))
for k,v in G.items():
    v.sort();print(k,[z[1:6] for z in (v if k[1]=="GAME" else v[:4])]); 
    if k[1]!="GAME":
        v5=sorted(v,key=lambda z:abs(z[4]-.5));print("     even:",v5[0][1:5])
