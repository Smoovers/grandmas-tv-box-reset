"""Replay the live strategy on December 2026 NFL games with a fake $100 bankroll (runs on GitHub Actions: needs Kalshi access)."""
import os, sys, json, math, time, csv
from datetime import datetime, timezone, timedelta
from statistics import NormalDist
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); sys.path.insert(0,ROOT)
import scanner as S
BASE="https://api.elections.kalshi.com/trade-api/v2"
BANK0=100.0
TAG=os.environ.get('TAG','base'); SUF=os.environ.get('SUF',''); WIN_START=os.environ.get('WIN_START','2026-11-28'); ONLY=set(filter(None,os.environ.get('ONLY','').split(','))); PRE_H=float(os.environ.get('PRE_H','0')); NO_BETS=os.environ.get('NO_BETS','0')=='1'; EXIT_MODE=os.environ.get('EXIT_MODE','model'); CAP_FRAC=float(os.environ.get('CAP_FRAC','0.02')); KELLY_FRAC=float(os.environ.get('KELLY_FRAC','0.25')); OPEN_FRAC=float(os.environ.get('OPEN_FRAC','0.20')); STOP_FRAC=float(os.environ.get('STOP_FRAC','0.05')); SURE_EDGE=float(os.environ.get('SURE_EDGE','0')); SURE_FRAC=float(os.environ.get('SURE_FRAC','0.6')); UNSURE_FRAC=float(os.environ.get('UNSURE_FRAC','0.1')); ALLIN_BELOW=float(os.environ.get('ALLIN_BELOW','0')); SHRINK_US=float(os.environ.get('SHRINK_US','1.0')); EXIT_HYST=float(os.environ.get('EXIT_HYST','0.01')); MAX_GAP_US=float(os.environ.get('MAX_GAP_US','0.20')); SKIP=set(filter(None,os.environ.get('SKIP','').split(',')))
MIN_EDGE=float(os.environ.get('MIN_EDGE','0.08')); MIN_ASK=float(os.environ.get('MIN_ASK','0.10')); MAX_ASK=float(os.environ.get('MAX_ASK','0.90')); PERSIST=int(os.environ.get('PERSIST','2')); LIQ_FRAC=float(os.environ.get('LIQ_FRAC','0')); MAX_DISAGREE=0.20; DELAY=30; STALE=300; STEP=60
NAMES={"ARI":"Arizona Cardinals","ATL":"Atlanta Falcons","BAL":"Baltimore Ravens","BUF":"Buffalo Bills","CAR":"Carolina Panthers","CHI":"Chicago Bears","CIN":"Cincinnati Bengals","CLE":"Cleveland Browns","DAL":"Dallas Cowboys","DEN":"Denver Broncos","DET":"Detroit Lions","GB":"Green Bay Packers","HOU":"Houston Texans","IND":"Indianapolis Colts","JAX":"Jacksonville Jaguars","KC":"Kansas City Chiefs","LA":"Los Angeles Rams","LAC":"Los Angeles Chargers","LV":"Las Vegas Raiders","MIA":"Miami Dolphins","MIN":"Minnesota Vikings","NE":"New England Patriots","NO":"New Orleans Saints","NYG":"New York Giants","NYJ":"New York Jets","PHI":"Philadelphia Eagles","PIT":"Pittsburgh Steelers","SEA":"Seattle Seahawks","SF":"San Francisco 49ers","TB":"Tampa Bay Buccaneers","TEN":"Tennessee Titans","WAS":"Washington Commanders"}
def kget(u):
    import urllib.error
    for i in range(8):
        try:
            time.sleep(0.22); return S.get_json(u)
        except urllib.error.HTTPError as e:
            if e.code==429: time.sleep(2+3*i); continue
            raise
    raise RuntimeError("rate limited: "+u)
def ts(s): return S.parse_time(s.replace("Z","+00:00") if s.endswith("Z") else s)
import os,gzip,json as _json
CACHE=os.path.join(os.path.dirname(__file__),"cache"); os.makedirs(CACHE,exist_ok=True)
def _cached(name,fn):
    f=os.path.join(CACHE,name+".json.gz")
    if os.path.exists(f):
        with gzip.open(f,"rt") as h: return _json.load(h)
    v=fn()
    with gzip.open(f,"wt") as h: _json.dump(v,h)
    return v
def side_won(side,hw): return {"home":hw=="H","away":hw=="A","home_no":hw!="H","away_no":hw!="A","tie_no":hw!="D"}[side]
def sidepf(side,ph,pa,pt,wp,pwa):
    if side=="home": return ph,wp
    if side=="away": return pa,pwa
    if side=="home_no": return 1-ph,1-wp
    if side=="away_no": return 1-pa,1-pwa
    if side=="tie_no": return (None if pt is None else 1-pt),1-max(1-wp-pwa,0)
def settled(series): return _cached('st_'+WIN_START+'_'+series,lambda:_settled_raw(series))
def _settled_raw(series):
    out=[]; cur=None; mn=int((datetime.strptime(WIN_START,'%Y-%m-%d')-timedelta(days=3)).replace(tzinfo=timezone.utc).timestamp())
    for _ in range(40):
        u=f"{BASE}/markets?series_ticker={series}&status=settled&limit=1000&min_close_ts={mn}"+(f"&cursor={cur}" if cur else "")
        j=kget(u); out+=j.get("markets",[]); cur=j.get("cursor")
        if not cur: break
    return out
def _trades_raw(ticker):
    out=[]; cur=None
    for _ in range(60):
        j=kget(f"{BASE}/markets/trades?ticker={ticker}&limit=1000"+(f"&cursor={cur}" if cur else "")); out+=j.get("trades",[]); cur=j.get("cursor")
        if not cur: break
    ser=[]
    for t in out:
        p=t.get("yes_price_dollars")
        p=float(p) if p is not None else (t["yes_price"]/100 if t.get("yes_price") is not None else None)
        try: cnt=float(t.get('count_fp') if t.get('count_fp') is not None else t.get('count') or 0)
        except Exception: cnt=0.0
        if p is not None: ser.append((ts(t["created_time"]),p,cnt))
    ser.sort(); return [(a.isoformat(),b,c) for a,b,c in ser]
import bisect
SZ={}
def trades(ticker):
    raw=_cached("tr2_"+ticker.replace("/","_"),lambda:_trades_raw(ticker))
    ds=[datetime.fromisoformat(a) for a,b,c in raw]; cum=[0.0]
    for a,b,c in raw: cum.append(cum[-1]+c)
    SZ[ticker]=(ds,cum)
    return [(d,b) for d,(a,b,c) in zip(ds,raw)]
def recent_vol(ticker,t,window=120):
    z=SZ.get(ticker)
    if not z: return 0.0
    ds,cum=z; hi=bisect.bisect_right(ds,t); lo=bisect.bisect_right(ds,t-timedelta(seconds=window)); return cum[hi]-cum[lo]
def last(ser,t):
    lo,hi=0,len(ser)
    while lo<hi:
        m=(lo+hi)//2
        if ser[m][0]<=t: lo=m+1
        else: hi=m
    return ser[lo-1] if lo else None
def main():
    sched=[]; tl={}; bank=BANK0; cash=BANK0; trades_log=[]; open_pos=[]; day_pnl={}; ll_m=ll_k=n_s=0.0
    CFG=[("nfl",["KXNFLGAME"]),("nba",["KXNBAGAME"]),("nhl",["KXNHLGAME"]),("soccer",["KXEPLGAME","KXLALIGAGAME","KXBUNDESLIGAGAME","KXSERIEAGAME","KXLIGUE1GAME","KXEREDIVISIEGAME","KXPRIMEIRALIGAGAME","KXSUPERLIGGAME","KXSCOTTISHPREMGAME","KXBELGIANPLGAME"])]
    for sport,serieslist in CFG:
        gp=os.path.join(HERE,f"{sport}_games{SUF}.csv"); tp=os.path.join(HERE,f"{sport}_timeline{SUF}.csv")
        if ONLY and sport not in ONLY: continue
        if not (os.path.exists(gp) and os.path.exists(tp)): print(f"{sport}: no data files, skipped"); continue
        games=list(csv.DictReader(open(gp)))
        for r in csv.DictReader(open(tp)):
            if sport=="nfl": tl.setdefault(r["game_id"],[]).append((ts(r["time_of_day"]),float(r["wp"]),1-float(r["wp"])))
            elif sport=="nba": tl.setdefault(r["game_id"],[]).append((ts(r["wallclock"]),float(r["wp"]),1-float(r["wp"])))
            else: tl.setdefault(r["game_id"],[]).append((ts(r["t"]),float(r["pH"]),float(r["pA"])))
        for k in tl: tl[k].sort()
        mk=[]
        for sr in serieslist:
            try: mk+=settled(sr)
            except Exception as ex: print("  series",sr,"skipped:",str(ex)[:60])
        ev=S.group_events(mk); print(f"{sport}: settled Kalshi markets {len(mk)}, events {len(ev)}, games in data {len(games)}")
        matched=0
        for g in games:
            if sport=="nfl": hn,an,gd,res=NAMES[g["home_team"]],NAMES[g["away_team"]],datetime.strptime(g["game_date"],"%Y-%m-%d").date(),("H" if float(g["result"])>0 else "A")
            elif sport=="nba": hn,an,gd,res=g["home_full"],g["away_full"],datetime.strptime(g["date"][:10],"%Y-%m-%d").date(),("H" if float(g["result"])>0 else "A")
            else: hn,an,gd,res=g["home_name"],g["away_name"],datetime.strptime(g["date"][:10],"%Y-%m-%d").date(),g["res"]
            g["home_name"],g["away_name"],g["sport"],g["res"]=hn,an,sport,res; found=None
            try:
                sg=float(g["spread_line"] if sport=="nfl" else g["sp"]); sig={"nfl":11.6,"nba":11.9}[sport]; g["prior"]=NormalDist().cdf(sg/sig)
            except Exception: g["prior"]=None
            if g["game_id"] not in tl: continue
            for e in ev.values():
                if len(e["teams"])!=2 or abs((e["date"]-gd).days)>1: continue
                (s1,m1),(s2,m2)=e["teams"]
                for (x,mx),(y_,my) in (((s1,m1),(s2,m2)),((s2,m2),(s1,m1))):
                    if S.name_match(x,hn) and S.name_match(y_,an): found=(mx,my); g['_tie']=e.get('tie')
            if not found: print(f"  {sport} no kalshi match:",g["game_id"],an,"@",hn); continue
            mh,ma=found; th,ta=trades(mh["ticker"]),trades(ma["ticker"]); g['tie_tr']=(trades(g['_tie']['ticker']) if (NO_BETS and sport=='soccer' and g.get('_tie')) else []); matched+=1
            if not th and not ta: print("  no trades:",g["game_id"]); continue
            sched.append((g,mh,ma,th,ta,res))
        print(f"{sport}: matched {matched}, with trade history {sum(1 for x in sched if x[0]['sport']==sport)}")
    # one chronological pass over all games
    events=[]
    for (g,mh,ma,th,ta,hw) in sched:
        line=tl[g["game_id"]]; t0,t1=line[0][0],line[-1][0]; t=t0
        if PRE_H>0 and g.get("prior") is not None:
            tp=t0-timedelta(hours=PRE_H)
            while tp<t0: events.append((tp,g["game_id"])); tp+=timedelta(seconds=300)
        while t<=t1+timedelta(minutes=1): events.append((t,g["game_id"])); t+=timedelta(seconds=STEP)
    sp_ll={}
    events.sort(); info={g["game_id"]:(g,mh,ma,th,ta,hw) for (g,mh,ma,th,ta,hw) in sched}; streak={}; entered=set(); settled_games=set()
    ends={gid:tl[gid][-1][0] for gid in info}
    for t,gid in events:
        g,mh,ma,th,ta,hw=info[gid]; line=tl[gid]
        # settle finished games
        if t>=ends[gid] and gid not in settled_games:
            settled_games.add(gid)
            for p in [p for p in open_pos if p["gid"]==gid]:
                won=side_won(p["side"],hw); pnl=p["n"]*((1-p["ask"]) if won else -p["ask"])-p["fee"]*p["n"]
                cash+=p["n"]*(1.0 if won else 0.0); p.update(result="WIN" if won else "LOSS",pnl=round(pnl,2)); trades_log.append(p); open_pos.remove(p)
                day_pnl[p["day"]]=day_pnl.get(p["day"],0)+pnl
            continue
        if gid in settled_games: continue
        w=[x for x in line if x[0]<=t-timedelta(seconds=DELAY)]
        pre=False
        if not w:
            if PRE_H>0 and g.get("prior") is not None: wp=g["prior"]; pwa=1-wp; pre=True
            else: continue
        else: wp=w[-1][1]; pwa=w[-1][2]
        lh,la=last(th,t),last(ta,t)
        ph=lh[1] if lh and (t-lh[0]).total_seconds()<=STALE else None; pa=la[1] if la and (t-la[0]).total_seconds()<=STALE else None
        if ph is None and pa is None: continue
        if ph is None: ph=1-pa
        if pa is None: pa=1-ph
        lt=last(g.get('tie_tr',[]),t); pt=lt[1] if lt and (t-lt[0]).total_seconds()<=STALE else None
        mid=ph if g["sport"]=="soccer" else (ph+(1-pa))/2
        y=1.0 if hw=="H" else 0.0; c=lambda p:min(max(p,0.01),0.99)
        if not pre: ll_m+=-(y*math.log(c(wp))+(1-y)*math.log(1-c(wp))); ll_k+=-(y*math.log(c(mid))+(1-y)*math.log(1-c(mid))); n_s+=1; sp_ll[g["sport"]]=sp_ll.get(g["sport"],[0,0,0]); sp_ll[g["sport"]][0]+=-(y*math.log(c(wp))+(1-y)*math.log(1-c(wp))); sp_ll[g["sport"]][1]+=-(y*math.log(c(mid))+(1-y)*math.log(1-c(mid))); sp_ll[g["sport"]][2]+=1
        if g["sport"]!="soccer" and SHRINK_US<1.0:   # Kalshi beat the model in NFL/NBA/NHL: only act on the part of the gap we trust
            wp=mid+SHRINK_US*(wp-mid); pwa=(1-mid)+SHRINK_US*(pwa-(1-mid))
        day=t.astimezone(timezone(timedelta(hours=-8))).date().isoformat()
        # ---- active management: sell when fair value is reached, take profit, or cut a loss
        for q in [q for q in open_pos if q["gid"]==gid]:
            pr,fair=sidepf(q["side"],ph,pa,pt,wp,pwa)
            if pr is None: continue
            bid=max(pr-0.01,0.01); why=None
            # model-driven: hold only while the model's fair value beats what selling now nets (after the sell fee)
            net_sell=bid-S.fee(bid); hold_ev=fair-EXIT_HYST   # 1c hysteresis so it doesn't flip-flop on noise
            if EXIT_MODE=="hold": why=None
            elif net_sell>=hold_ev:
                why="fair-reached" if bid>q["ask"] else "edge-gone"
                if EXIT_MODE=="losses_only" and why=="fair-reached": why=None
                if EXIT_MODE=="profits_only" and why=="edge-gone": why=None
            if why:
                pnl_x=q["n"]*(bid-q["ask"])-q["fee"]*q["n"]-S.fee(bid)*q["n"]; cash+=q["n"]*bid
                q.update(result="EXIT-"+why,pnl=round(pnl_x,2),exit=round(bid,2)); trades_log.append(q); open_pos.remove(q); day_pnl[day]=day_pnl.get(day,0)+pnl_x
        if abs(wp-mid)>(MAX_DISAGREE if g['sport']=='soccer' else MAX_GAP_US) or g['sport'] in SKIP: continue
        cands=[("home",wp,ph,mh["ticker"]),("away",pwa,pa,ma["ticker"])]
        if NO_BETS and g["sport"]=="soccer":
            cands+=[("home_no",1-wp,1-ph,mh["ticker"]),("away_no",1-pwa,1-pa,ma["ticker"])]
            if pt is not None and g.get("_tie"): cands.append(("tie_no",1-max(1-wp-pwa,0),1-pt,g["_tie"]["ticker"]))
        OPP={"home":"home_no","home_no":"home","away":"away_no","away_no":"away"}
        for side,ps,price,tk in cands:
            if (gid,OPP.get(side,"-")) in entered: continue
            ask=min(price+0.01,0.99); e=S.edge(ps,ask) if MIN_ASK<=ask<=MAX_ASK else -1
            k=(gid,side); streak[k]=streak.get(k,0)+1 if e>=MIN_EDGE else 0
            exposure=sum(p["n"]*p["ask"] for p in open_pos)
            cost=ask+S.fee(ask); kelly=max((ps-cost)/(1-cost),0.0) if cost<0.995 else 0.0                       # full-Kelly fraction of bankroll
            roll=BANK0+sum(q["pnl"] for q in trades_log); stake=(min(CAP_FRAC*roll, KELLY_FRAC*kelly*roll) if SURE_EDGE<=0 else ((SURE_FRAC if e>=SURE_EDGE else UNSURE_FRAC)*roll)); stake=(cash if (ALLIN_BELOW>0 and roll<ALLIN_BELOW and e>=MIN_EDGE) else stake); n=int(stake//ask)
            if LIQ_FRAC>0: n=min(n,int(LIQ_FRAC*recent_vol(tk,t)))
            if streak[k]>=PERSIST and k not in entered and n>=1 and exposure+n*ask<=OPEN_FRAC*roll and cash>=n*ask+n*S.fee(ask) and day_pnl.get(day,0)>-STOP_FRAC*roll:
                entered.add(k); cash-=n*ask+n*S.fee(ask) -0  # pay price now; fee tracked in pnl
                cash+=n*S.fee(ask)  # fee is deducted at settlement in pnl; keep cash simple
                open_pos.append(dict(gid=gid,side=side,label=("NO " if side.endswith("_no") else "")+("Draw" if side=="tie_no" else (g["home_name"] if side.startswith("home") else g["away_name"])),sport=g["sport"],ask=round(ask,2),wp=round(ps,3),n=n,fee=S.fee(ask),t=t.isoformat(timespec="seconds"),day=day,sd_clock=(w[-1][0].isoformat(timespec="seconds") if w else "pregame")))
    # settle anything still open at the end of the replay (all games here are finished)
    for p in list(open_pos):
        hw=info[p["gid"]][5]; won=side_won(p["side"],hw); pnl=p["n"]*((1-p["ask"]) if won else -p["ask"])-p["fee"]*p["n"]
        p.update(result="WIN" if won else "LOSS",pnl=round(pnl,2)); trades_log.append(p); open_pos.remove(p); day_pnl[p["day"]]=day_pnl.get(p["day"],0)+pnl
    def hold_pnl(p):
        hw=info[p["gid"]][5]; won=side_won(p["side"],hw); return p["n"]*((1-p["ask"]) if won else -p["ask"])-p["fee"]*p["n"]
    hold_total=round(sum(hold_pnl(p) for p in trades_log),2); exits=[p for p in trades_log if p["result"].startswith("EXIT")]
    by_reason={}
    for p in exits: by_reason.setdefault(p["result"],[0,0.0,0.0]); by_reason[p["result"]][0]+=1; by_reason[p["result"]][1]+=p["pnl"]; by_reason[p["result"]][2]+=hold_pnl(p)
    pnl=sum(p["pnl"] for p in trades_log); wins=sum(1 for p in trades_log if p["pnl"]>0)
    out=dict(bankroll_start=BANK0,bankroll_end=round(BANK0+pnl,2),pnl=round(pnl,2),trades=len(trades_log),wins=wins,staked=round(sum(p["n"]*p["ask"] for p in trades_log),2),
             games_replayed=len(sched),same_entries_held_to_end_pnl=hold_total,exits={k:dict(n=v[0],pnl_exit=round(v[1],2),pnl_if_held=round(v[2],2)) for k,v in by_reason.items()},by_sport={k:dict(games=sum(1 for x in sched if x[0]['sport']==k),trades=sum(1 for p in trades_log if p['sport']==k),pnl=round(sum(p['pnl'] for p in trades_log if p['sport']==k),2),logloss_model=round(v[0]/v[2],4),logloss_market=round(v[1]/v[2],4)) for k,v in sp_ll.items()},samples=int(n_s),logloss_model=round(ll_m/max(n_s,1),4),logloss_market=round(ll_k/max(n_s,1),4),by_day={k:round(v,2) for k,v in sorted(day_pnl.items())},trade_list=trades_log)
    eq=BANK0; pk=BANK0; dd=0.0
    for p_ in sorted(trades_log,key=lambda z:z["t"]): eq+=p_["pnl"]; pk=max(pk,eq); dd=max(dd,(pk-eq)/pk)
    out.update(tag=TAG,cap_frac=CAP_FRAC,kelly_frac=KELLY_FRAC,open_frac=OPEN_FRAC,stop_frac=STOP_FRAC,max_drawdown=round(dd,3),sure_edge=SURE_EDGE,allin_below=ALLIN_BELOW,shrink_us=SHRINK_US,max_gap_us=MAX_GAP_US,pre_hours=PRE_H,exit_mode=EXIT_MODE,no_bets=NO_BETS,min_edge=MIN_EDGE,persist=PERSIST,liq_frac=LIQ_FRAC,min_ask=MIN_ASK,max_ask=MAX_ASK,skip=sorted(SKIP),exit_hyst=EXIT_HYST)
    json.dump(out,open(os.path.join(HERE,"results_"+TAG+".json"),"w"),indent=1)
    print(json.dumps({k:v for k,v in out.items() if k!="trade_list"},indent=1))
    for p in trades_log: print(f"  {p['t'][:16]} {p['label']:24s} ask {p['ask']:.2f} model {p['wp']:.0%} x{p['n']} -> {p['result']} {p['pnl']:+.2f}  [{p['gid']}]")
if __name__=="__main__": main()
