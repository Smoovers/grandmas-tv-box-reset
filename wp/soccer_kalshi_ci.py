"""Cycle 31: game-clustered CIs on the Kalshi pregame track (wp/soccer_pregame_track.json).
Guesses written BEFORE running:
1. Short-priced (ask>=0.70) hit minus mean ask is +11 raw, but the game-clustered 95% CI is wide (lower bound under +4).
2. Gap is bigger for 'NO team' sides than 'NO Draw' sides (draw price is calibrated: |gap|<5 pts).
3. Market mid beats model on log loss, but CI of the difference crosses 0 at 26 games.
4. Average ask-bid at entry >= 2 pts, i.e. bigger than the FD-close favourite underpricing (1-3 pts).
"""
import json,math,random
random.seed(1)
o=json.load(open('wp/soccer_pregame_track.json'))
games=sorted(set(x['g'] for x in o)); by={g:[x for x in o if x['g']==g] for g in games}
def boot(f,B=4000):
    v=[]
    for _ in range(B):
        xs=[x for g in random.choices(games,k=len(games)) for x in by[g]]
        v.append(f(xs))
    v.sort(); return v[int(.025*B)],v[int(.975*B)]
def gap(xs):
    s=[x for x in xs if x['ask0']>=0.70]
    return sum(x['y']-x['ask0'] for x in s)/len(s) if s else 0
def gap_sub(pred):
    def f(xs):
        s=[x for x in xs if x['ask0']>=0.70 and pred(x)]
        return sum(x['y']-x['ask0'] for x in s)/len(s) if s else 0
    return f
def ll(p,y,e=1e-3): p=min(1-e,max(e,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))
def dll(xs): return sum(ll(x['model'],x['y'])-ll(x['mid0'],x['y']) for x in xs)/len(xs)
print('games',len(games),'sides',len(o))
print('1 short gap',round(gap(o),3),boot(gap))
dr=lambda x:x['lbl']=='NO Draw'
print('2 NO Draw',round(gap_sub(dr)(o),3),boot(gap_sub(dr)),'n',sum(1 for x in o if x['ask0']>=.7 and dr(x)))
print('2 NO team',round(gap_sub(lambda x:not dr(x))(o),3),boot(gap_sub(lambda x:not dr(x))),'n',sum(1 for x in o if x['ask0']>=.7 and not dr(x)))
print('3 ll model-mid',round(dll(o),4),boot(dll))
sp=[x['ask0']-x['bid0'] for x in o if x['ask0']>=.7]
print('4 mean spread short',round(sum(sp)/len(sp),4))
# mid-based gap (no spread)
print('mid gap',round(sum(x['y']-x['mid0'] for x in o if x['ask0']>=.7)/sum(1 for x in o if x['ask0']>=.7),3))
