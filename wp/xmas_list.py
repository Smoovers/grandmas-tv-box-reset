"""12-25 lists. est = 0.2*model + 0.8*Kalshi mid (best weight on the 2,544 graded 12-23 NBA props; weight borrowed for NFL). Rules: gap >15 = no action, returning players flagged, spread<=4c."""
import json,re,math,numpy as np,pandas as pd
pd.set_option("display.width",220); fee=lambda p: math.ceil(.07*p*(1-p)*100-1e-9)/100; rows=[]
N=json.load(open("data/nba_slate.json"));px={m["ticker"]:m for v in N.values() if isinstance(v,list) for m in v}
for r in json.load(open("data/nba_props_20261225.json")):
    m=px.get(r["ticker"]); 
    if not m or not m.get("yes_ask_dollars"): continue
    rows.append(dict(sp="NBA",g=r["ticker"].split("-")[1][7:],player=r["player"],team=r["team"],stat=r["stat"],line=r["line"],pm=r["model"],pp=r["plain"],yb=float(m["yes_bid_dollars"]),ya=float(m["yes_ask_dollars"]),t=r["ticker"]))
for r in pd.read_pickle("/tmp/nflR.pkl").to_dict("records"): rows.append(dict(sp="NFL",g=r["g"],player=r["player"],team=r["team"],stat=r["stat"],line=r["line"],pm=r["p_model"],pp=r["p_plain"],yb=r["yes_bid"],ya=r["yes_ask"],t=r["ticker"]))
for g in("GBCHI","BUFDEN","LASEA"):
    for r in json.load(open(f"data/nfl_td_scored_{g}.json")): rows.append(dict(sp="NFL",g=g,player=r["player"],team=r["team"],stat="TD",line=r["bet"],pm=r["p_model"],pp=r["p_model"],yb=r["yes_bid"],ya=r["yes_ask"],t=r["ticker"]))
# NBA returning players
d=pd.read_parquet("/tmp/nbap/pb2027.parquet");d=d[d.season_type==2];d["game_date"]=pd.to_datetime(d.game_date);d["min"]=pd.to_numeric(d.minutes,errors="coerce");ret={}
for n in {r["player"] for r in rows if r["sp"]=="NBA"}:
    x=d[d.athlete_display_name==n]
    if x.empty: ret[n]="no data";continue
    tid=x.sort_values("game_date").team_id.iloc[-1];tg=d[d.team_id==tid].drop_duplicates("game_id").sort_values("game_date");pl=set(x[x["min"]>0].game_id);f=[i in pl for i in tg.game_id][-14:]
    miss=f.count(False)
    if miss>=5 or not f[-1]: ret[n]=f"missed {miss}/14, last {''.join('1' if i else '0' for i in f)}"
print("FLAGGED",ret)
O=[]
for r in rows:
    mid=(r["ya"]+r["yb"])/2
    if r["ya"]-r["yb"]>.045: continue
    for side in("YES","NO"):
        a=r["ya"] if side=="YES" else 1-r["yb"];s=lambda p:p if side=="YES" else 1-p
        O.append({**r,"side":side,"ask":round(a,2),"model":round(s(r["pm"]),2),"plain":round(s(r["pp"]),2),"est":round(.2*s(r["pm"])+.8*s(mid),3),"gap":round(100*(s(r["pm"])-s(mid))),"edge_m":round(100*(s(r["pm"])-a-fee(a))),"flag":ret.get(r["player"],"")})
O=pd.DataFrame(O);O["edge_est"]=(100*(O.est-O.ask-O.ask.map(fee))).round(1);c=["sp","g","player","team","stat","line","side","ask","model","plain","est","gap","edge_m","edge_est","flag"]
O["min2"]=O[["model","plain"]].min(axis=1)
b=O[O.ask.between(.70,.92)&(O.gap.abs()<=15)&(O.min2>=O.ask-.03)].sort_values("est",ascending=False).drop_duplicates(["player"]).copy()
for s in("NBA","NFL"): print("\nBE RIGHT",s);print(b[b.sp==s].head(22)[c].to_string(index=False))
e=O[O.ask.between(.25,.72)&(O.gap<=15)&(O.edge_m>=5)&(O.min2-O.ask>=.04)].sort_values("edge_m",ascending=False).drop_duplicates(["player"])
for s in("NBA","NFL"): print("\nEDGE",s);print(e[e.sp==s].head(16)[c].to_string(index=False))
O.to_json("data/xmas_scored.json",orient="records")
print("\nLINES");X=json.load(open("data/nfl_xmas.json"))
for D,k in((N,("KXNBAGAME","KXNBASPREAD","KXNBATOTAL")),(X,("KXNFLGAME","KXNFLSPREAD","KXNFLTOTAL"))):
    for ser in k:
        for m in D[ser]:
            if "26DEC25" in m["event_ticker"] and m.get("yes_ask_dollars") and (ser.endswith("GAME") or .30<=float(m["yes_ask_dollars"])<=.88): print(m["event_ticker"].split("-")[1][7:],ser[5:],m["yes_sub_title"],m["yes_bid_dollars"][:4],m["yes_ask_dollars"][:4])
