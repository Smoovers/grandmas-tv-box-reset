"""Board search: every upcoming Kalshi game in NFL/NBA/NHL/soccer vs de-vigged sportsbook fair value.
Read-only. Lists YES and NO sides, ranked by edge after fees. Never trades. Runs on Actions (needs Kalshi + Odds API)."""
import os, sys, json
from datetime import datetime, timezone, timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scanner as S
BANK=float(os.environ.get("BANK","47")); HORIZON_H=int(os.environ.get("HORIZON_H","40")); MIN_SHOW=float(os.environ.get("MIN_SHOW","0.02"))
key=os.environ.get("ODDS_API_KEY"); now=datetime.now(timezone.utc); state=S.load_state()
os.environ.setdefault("GITHUB_EVENT_NAME","workflow_dispatch")   # manual-run credit rules
sports=S.SPORTS+S.discover_soccer(key,state,now)
rows=[]; seen_games=0; unmatched=[]
for sp in sports:
    sp=dict(sp); sp["window"]=HORIZON_H; sp["refresh"]=max(sp.get("refresh",60),60)
    try: ev,_=S.fetch_events(sp,key,state.setdefault("events_cache",{}),now)
    except Exception as ex: print(sp["name"],"events failed",ex); continue
    games=S.get_fairs(sp,key,state,now,ev)
    if not games: continue
    try: events=S.group_events(S.kalshi_markets(sp["series"]))
    except Exception as ex: print(sp["name"],"Kalshi failed",ex); continue
    for g in games:
        kick=S.parse_time(g["commence_time"])
        if not (timedelta(0)<kick-now<=timedelta(hours=HORIZON_H)): continue
        mk=S.match_game(g,events)
        if not mk: unmatched.append(f"{sp['name']}: {g['away_team']} @ {g['home_team']}"); continue
        seen_games+=1
        for label,m in mk.items():
            pf=g["probs"].get(label)
            if pf is None: continue
            ya=S.price(m,"yes_ask"); na=S.price(m,"no_ask")
            yb=S.price(m,"yes_bid")
            if na is None and yb is not None: na=1-yb
            for side,fair,ask in (("YES",pf,ya),("NO",1-pf,na)):
                if ask is None or not (0.08<=ask<=0.92): continue
                e=S.edge(fair,ask)
                rows.append(dict(sport=sp["name"],game=f"{g['away_team']} @ {g['home_team']}",kick=kick,what=("Draw" if label.lower() in("draw","tie") else label),side=side,ask=ask,fair=fair,edge=e,books=g["probs"].get("_books"),ticker=m["ticker"]))
rows.sort(key=lambda r:-r["edge"])
PT=S.PT; out=[f"# Kalshi board  ({now.astimezone(PT):%a %b %d %I:%M %p} PT)\n",f"Games compared: {seen_games} in next {HORIZON_H}h. Fair value = median de-vigged sportsbook price. Edge = fair - ask - fee. Bankroll used for sizing: ${BANK:.0f}.\n","Not financial advice. Check the live ask before trading.\n"]
shown=[r for r in rows if r["edge"]>=MIN_SHOW]
out.append(f"## Candidates with edge >= {MIN_SHOW*100:.0f} pts ({len(shown)})\n")
out.append("| Sport | Game (PT kickoff) | Bet | Ask | Fair | Edge | 5% size | Books |\n|---|---|---|---|---|---|---|---|")
for r in shown[:40]:
    n5=int(0.05*BANK//(r["ask"]+S.fee(r["ask"])))
    out.append(f"| {r['sport']} | {r['game']} ({r['kick'].astimezone(PT):%a %I:%M %p}) | {r['what']} {r['side']} | {r['ask']:.2f} | {r['fair']:.1%} | {r['edge']*100:+.1f} | {n5} ct (~${n5*(r['ask']+S.fee(r['ask'])):.2f}) | {r['books']} |")
if not shown: out.append("| none | | | | | | | |")
by={}
for r in rows: by.setdefault(r["sport"],[]).append(r["edge"])
out.append("\n## Best edge per league\n"); 
for k,v in sorted(by.items(),key=lambda kv:-max(kv[1])): out.append(f"- {k}: best {max(v)*100:+.1f} pts across {len(v)} sides")
if unmatched: out.append("\n## Odds games with no Kalshi market\n"+"\n".join("- "+u for u in unmatched[:20]))
out.append("\n## Every game compared (all sides, best first)\n")
games={}
for r in rows: games.setdefault((r["sport"],r["game"],r["kick"]),[]).append(r)
for (sp_,gm,kick),rs in sorted(games.items(),key=lambda kv:kv[0][2]):
    out.append(f"**{sp_}: {gm}** ({kick.astimezone(PT):%a %I:%M %p} PT)")
    for r in sorted(rs,key=lambda r:-r["edge"])[:4]: out.append(f"- {r['what']} {r['side']}: ask {r['ask']:.2f}, fair {r['fair']:.1%}, edge {r['edge']*100:+.1f} pts")
txt="\n".join(out); print(txt); open("board.md","w").write(txt); print("credits_left",state.get("credits_left"))
