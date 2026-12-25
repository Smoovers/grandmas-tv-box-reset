"""Conviction list: model AND last-10 average both beat Kalshi's price by 5-10 pts (bigger gaps did worse on 12-23), ranked by my own number (mean of the two), one per player."""
import json,numpy as np,pandas as pd
pd.set_option("display.width",220)
S=pd.DataFrame(json.load(open("data/nba_props_snapshot_20261223.json")));M={}
for f in("nba_settle","nba_settle2"): M.update(json.load(open(f"data/{f}.json"))["m"])
S["res"]=S.ticker.map(lambda t:M.get(t,{}).get("result"));S=S[S.res.isin(["yes","no"])];R=[]
for r in S.to_dict("records"):
    for s in(1,0):
        f=lambda p:p if s else 1-p;k=f(r["kmid"]);R.append((r["player"],k,f(r["p_yes"]),f(r["plain_yes"]),(r["res"]=="yes")==bool(s)))
D=pd.DataFrame(R,columns=["pl","k","m","p","hit"]);D["c"]=D[["m","p"]].min(axis=1)-D.k;D["own"]=(D.m+D.p)/2
x=D[D.k.between(.55,.90)&D.c.between(.05,.10)&(D.m-D.k<=.15)].sort_values("own",ascending=False).drop_duplicates("pl");print("12/23 pool",len(x),"hit",round(x.hit.mean(),3),"price",round(x.k.mean(),3));t=x.head(20);print("top20",int(t.hit.sum()),"price",round(t.k.mean(),3))
px={m["ticker"]:m for f in("nfl_xmas","nba_slate") for v in json.load(open(f"data/{f}.json")).values() if isinstance(v,list) for m in v if isinstance(m,dict) and "ticker" in m}
bad={"Colston Loveland","Stephen Curry","Draymond Green","LeBron James","Donte DiVincenzo","Jonathan Kuminga","Adem Bona","Emanuel Wilson","RJ Harvey"};W=[]
for r in json.load(open("data/xmas_scored.json")):
    if r["player"] in bad or r["flag"] or r["team"]=="LAL" or (r["team"]=="LA" and r["stat"] in("receptions","TD","receiving_yards")) or (r["stat"]=="TD" and r["player"] in("Bo Nix","Josh Allen","Jordan Love","Caleb Williams","Sam Darnold")): continue
    m=px.get(r["t"])
    if not m: continue
    b,a=float(m["yes_bid_dollars"]),float(m["yes_ask_dollars"]);y=r["side"]=="YES";k=a if y else 1-b;mid=(a+b)/2 if y else 1-(a+b)/2;c=min(r["model"],r["plain"])-mid
    if a-b>.045 or b<=0 or not .55<=k<=.90 or r["model"]-mid>.15 or not .05<=round(c,3)<=.105: continue
    W.append((r["g"],r["player"],r["stat"],r["line"],r["side"],round(k,2),r["model"],r["plain"],(r["model"]+r["plain"])/2,r["t"]))
W=pd.DataFrame(W,columns="g player stat line side ask model plain own t".split()).sort_values("own",ascending=False).drop_duplicates("player");print(len(W));print(W.head(26).drop(columns="t").round(3).to_string(index=False));W.head(20).to_json("data/top20_20261225.json",orient="records")
