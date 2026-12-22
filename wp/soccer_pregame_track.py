"""Pregame paper track for soccer: Kalshi price at first pregame log vs at kickoff (CLV) and result.
Reads soccer_log.jsonl (rows: t,g,ph,min,sc,sides=[label,model,ask,bid]). Paper only, read-only.
Assumes the first team in sides is the home team (checked on a known game in log).
"""
import json,collections,math,sys
rows=[json.loads(l) for l in open('soccer_log.jsonl')]
g=collections.defaultdict(list)
for r in rows: g[r['g']].append(r)
out=[]
for k,v in g.items():
    v.sort(key=lambda r:r['t'])
    pre=[r for r in v if r['ph']=='pregame']; live=[r for r in v if r['ph']=='live']
    if not pre or not live: continue
    last=max(live,key=lambda r:(r['min'],r['t']))
    if last['min']<88: continue
    h,a=map(int,last['sc'].split('-'))
    first,close=pre[0],pre[-1]
    names=[s[0][:-4] for s in first['sides'] if s[0].endswith(' YES') and not s[0].startswith('Draw')]
    if len(names)<2: continue
    home,away=names[0],names[1]
    res={'home':h>a,'away':a>h,'draw':h==a}
    def outc(lbl):
        if lbl=='Draw YES': return res['draw']
        if lbl=='NO Draw': return not res['draw']
        if lbl.endswith(' YES'):
            n=lbl[:-4]; return res['home'] if n==home else res['away']
        n=lbl[3:]; return not (res['home'] if n==home else res['away'])
    cs={s[0]:s for s in close['sides']}
    for s in first['sides']:
        lbl,model,ask,bid=s[:4]
        c=cs.get(lbl)
        if not c: continue
        out.append(dict(g=k,lbl=lbl,model=model,ask0=ask,bid0=bid,mid0=(ask+bid)/2,midC=(c[2]+c[3])/2,askC=c[2],y=int(outc(lbl)),
                        hrs=(__import__('datetime').datetime.fromisoformat(close['t'])-__import__('datetime').datetime.fromisoformat(first['t'])).total_seconds()/3600))
json.dump(out,open('wp/soccer_pregame_track.json','w'))
n=len(set(o['g'] for o in out)); print('games',n,'sides',len(out))
def brier(f,xs): return sum((f(o)-o['y'])**2 for o in xs)/len(xs)
def ll(f,xs):
    e=1e-3; return -sum(o['y']*math.log(min(1-e,max(e,f(o))))+(1-o['y'])*math.log(1-min(1-e,max(e,f(o)))) for o in xs)/len(xs)
for nm,f in [('model',lambda o:o['model']),('mid_entry',lambda o:o['mid0']),('mid_close',lambda o:o['midC'])]:
    print(nm,'brier %.4f ll %.4f'%(brier(f,out),ll(f,out)))
print('mean hrs entry->close %.1f'%(sum(o['hrs'] for o in out)/len(out)))
# short-priced sides (entry ask 0.65-0.95)
sp=[o for o in out if 0.65<=o['ask0']<=0.95]
print('short-priced n',len(sp),'games',len(set(o['g'] for o in sp)))
print(' hit %.3f  mean ask %.3f  mean model %.3f  mean closeMid %.3f'%(sum(o['y'] for o in sp)/len(sp),sum(o['ask0'] for o in sp)/len(sp),sum(o['model'] for o in sp)/len(sp),sum(o['midC'] for o in sp)/len(sp)))
clv=[o['midC']-o['ask0'] for o in sp]
m=sum(clv)/len(clv); sd=(sum((x-m)**2 for x in clv)/(len(clv)-1))**.5
print(' CLV (close mid - entry ask) %.4f +/- %.4f'%(m,sd/len(clv)**.5))
# model-edge buckets
for lo,hi in [(-1,-0.03),(-0.03,0.03),(0.03,1)]:
    b=[o for o in sp if lo<=o['model']-o['ask0']<hi]
    if b: print(' model-ask in [%.2f,%.2f): n %d hit %.3f ask %.3f model %.3f CLV %.4f'%(lo,hi,len(b),sum(o['y'] for o in b)/len(b),sum(o['ask0'] for o in b)/len(b),sum(o['model'] for o in b)/len(b),sum(o['midC']-o['ask0'] for o in b)/len(b)))
# per-game table of short-priced sides (one per game: highest ask)
seen={}
for o in sp:
    if o['g'] not in seen or o['ask0']>seen[o['g']]['ask0']: seen[o['g']]=o
for o in seen.values(): print(' ',o['g'],o['lbl'],'ask0 %.2f close %.2f model %.2f won %d'%(o['ask0'],o['midC'],o['model'],o['y']))
