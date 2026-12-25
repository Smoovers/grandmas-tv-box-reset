"""Edge-style list: price .20-.65, model and recent average both beat the price. Backcheck on 12-23 first."""
import json,numpy as np,pandas as pd
pd.set_option("display.width",220)
S=pd.DataFrame(json.load(open("data/nba_props_snapshot_20261223.json")));M={}
for f in("nba_settle","nba_settle2"): M.update(json.load(open(f"data/{f}.json"))["m"])
S["res"]=S.ticker.map(lambda t:M.get(t,{}).get("result"));S=S[S.res.isin(["yes","no"])];R=[]
for r in S.to_dict("records"):
    for s in(1,0):
        f=lambda p:p if s else 1-p;k=f(r["kmid"]);R.append((r["player"],r["stat"],k,f(r["p_yes"]),f(r["plain_yes"]),(r["res"]=="yes")==bool(s)))
D=pd.DataFrame(R,columns=["pl","st","k","m","p","hit"]);D["c"]=D[["m","p"]].min(axis=1)-D.k
def rep(n,x): print(n,"n",len(x),"hit",round(x.hit.mean(),3),"price",round(x.k.mean(),3),"roi before fees",round((x.hit/x.k-1).mean(),3))
for a,b in((.2,.35),(.35,.5),(.5,.65),(.65,.9)):
    for lo,hi in((.04,.10),(.10,.20)): rep(f"price {a}-{b} margin {lo}-{hi}",D[D.k.between(a,b)&D.c.between(lo,hi)])
x=D[D.k.between(.2,.65)&D.c.between(.04,.15)].sort_values("c",ascending=False).drop_duplicates("pl");rep("one per player .2-.65",x);rep("  top 15",x.head(15))
o=json.load(open("data/nba_props_ranked_20261223.json"));print("original list sample",str(o)[:300])
g=json.load(open("data/nfl_xmas.json"));n=json.load(open("data/nba_slate.json"));print("PRICES",g["_at"],n["_at"])
px={m["ticker"]:m for q in(g,n) for v in q.values() if isinstance(v,list) for m in v if isinstance(m,dict) and "ticker" in m}
bad={"Colston Loveland","Stephen Curry","Draymond Green","LeBron James","Donte DiVincenzo","Jonathan Kuminga","Adem Bona","Emanuel Wilson","RJ Harvey"};W=[]
for r in json.load(open("data/xmas_scored.json")):
    if r["g"]=="SASNYK" or r["player"] in bad or r["flag"] or r["team"]=="LAL" or (r["team"]=="LA" and r["player"] in("Konata Mumpfield","Colby Parkinson","Xavier Smith","Tutu Atwell","CJ Daniels","Kyren Williams")) or (r["stat"]=="TD" and r["player"] in("Bo Nix","Josh Allen","Jordan Love","Caleb Williams","Sam Darnold") and "pass" not in r["line"]): continue
    m=px.get(r["t"])
    if not m or not m.get("yes_ask_dollars"): continue
    b,a=float(m["yes_bid_dollars"]),float(m["yes_ask_dollars"]);y=r["side"]=="YES";k=a if y else 1-b;mid=(a+b)/2 if y else 1-(a+b)/2;c=min(r["model"],r["plain"])-mid
    if a-b>.045 or b<=0 or not .20<=k<=.67 or r["model"]-mid>.155 or c<.04: continue
    W.append((r["g"],r["player"],r["stat"],r["line"],r["side"],round(k,2),round(r["ask"],2),r["model"],r["plain"],round(100*c),round(10*(1-k)/k,1)))
W=pd.DataFrame(W,columns="g player stat line side ask old model plain margin win10".split()).sort_values(["margin","model"],ascending=False);print(W.drop_duplicates(["player","stat"]).head(60).to_string(index=False))
