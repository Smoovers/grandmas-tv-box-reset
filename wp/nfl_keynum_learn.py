"""NFL learn-the-game #4: key numbers + totals + OT vs the CLOSING MARKET (nfldata games.csv). Arg: games.csv.
Guesses written BEFORE running:
1. An empirical key-number model (P(margin-spread=k) from 2018-22 by rounding the spread to nearest 0.5, smoothed) turns the closing spread into a win prob that beats normal(spread) by >=0.002 log loss out of time (2023-26), and ties the devigged moneyline (|diff|<0.002).
2. Favorites at exactly -3 win ~60% and the devigged ML says ~60% (market knows the key number): ML calibrated within 3 pts at spread 3 and 7.
3. Total points: over rate ~49% (push ~2-3% on integer lines), mean (total - line) within +/-0.7 pts both halves; mean total points rising since 2022 and the line lags (resid > 0 in test).
4. OT share ~6% overall, ~9% when |spread|<=3 and ~3% when |spread|>=10.
5. Home win rate fell after 2022 (53 -> 51%) but home still beats the spread-implied rate: mean(result - spread) ~0 both halves.
6. Divisional games: dogs cover no more than non-divisional (diff within +/-3 pts, noise).
Train 2018-22, test 2023-26 REG."""
import sys,numpy as np,pandas as pd
from scipy.stats import norm
rng=np.random.default_rng(3)
g=pd.read_csv(sys.argv[1]);g=g[(g.season>=2018)&(g.game_type=='REG')&g.result.notna()&g.spread_line.notna()].copy()
def ml(m):return np.where(m<0,-m/(-m+100),100/(m+100))
g['pml']=ml(g.home_moneyline)/(ml(g.home_moneyline)+ml(g.away_moneyline))
g['y']=np.where(g.result>0,1.,np.where(g.result==0,.5,0.))
tr=g[g.season<=2022].copy();te=g[g.season>=2023].copy()
def ll(p,y):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
def ci(a,B=2000):
    m=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(B)];return a.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
s=min(np.arange(11,15,.1),key=lambda s:ll(norm.cdf(tr.spread_line/s),tr.y).mean())
# empirical: residual r=result-spread on train, as home-margin relative. P(home win | spread S)=P(S+r>0)+.5P(S+r==0) using train residual dist (integer-valued shifted by frac of S)
# pool residual distribution by spread bucket of S (|S| groups) is too thin; use margin distribution: M = S_round + e, e from train with kernel
res=(tr.result-tr.spread_line).values
def emp_p(S,h=1.0):
    # smoothed: P(S+r>0) with r drawn from empirical train residuals; integer margins so margin >0 means >=1
    out=[]
    for x in S:
        m=x+res  # margins (non-integer if S half) -> treat as continuous around
        out.append(((m>0.5).mean()+0.0)+0.5*(np.abs(m)<0.5).mean())
    return np.array(out)
# the empirical-residual approach carries the key number via the lattice only if S integer: use exact-lattice version
def lat_p(S):
    out=[]
    for x in S:
        m=np.round(x+res) if abs(x*2-round(x*2))<1e-9 else x+res
        out.append((m>0).mean()+0.5*(m==0).mean())
    return np.array(out)
tm=te[te.pml.notna()].copy()
tm['pn']=norm.cdf(tm.spread_line/s);tm['pe']=lat_p(tm.spread_line.values)
# NOTE residual r = result - spread has lattice integer only if spread integer; for half spreads margins are integers anyway, so margin=round(S+r) is the right lattice
tm['pe']=np.array([ (np.round(x+res)>0).mean()+.5*(np.round(x+res)==0).mean() for x in tm.spread_line.values])
print(f"sigma {s:.1f} test n={len(tm)}")
for nm,a,b in [('emp-key minus normal','pe','pn'),('ML minus normal','pml','pn'),('ML minus emp-key','pml','pe')]:
    d=(ll(tm[a],tm.y)-ll(tm[b],tm.y)).values;print("G1 logloss %s: %.4f (%.4f..%.4f)"%(nm,*ci(d)))
print("   logloss normal %.4f emp %.4f ML %.4f"%(ll(tm.pn,tm.y).mean(),ll(tm.pe,tm.y).mean(),ll(tm.pml,tm.y).mean()))
# G2 favourite side win rate at key spreads, all years and by halves
g['fav_home']=g.spread_line>0;g['fav_won']=np.where(g.fav_home,g.result>0,g.result<0).astype(float)
g['fav_push']=(g.result==0)
g['pfav']=np.where(g.fav_home,g.pml,1-g.pml)
for S in (3,6,7,10):
    x=g[(g.spread_line.abs()==S)&g.pml.notna()];t=x[x.season<=2022];u=x[x.season>=2023]
    pn=norm.cdf(S/s)
    print(f"G2 |spread|={S}: n={len(x)} fav win {x.fav_won.mean():.3f}+/-{np.sqrt(x.fav_won.mean()*(1-x.fav_won.mean())/len(x)):.3f}  ML devig {x.pfav.mean():.3f}  normal {pn:.3f}  | train {t.fav_won.mean():.3f}(n={len(t)}) test {u.fav_won.mean():.3f}(n={len(u)})")
# G3 totals
t=g[g.total_line.notna()].copy();t['e']=t.total-t.total_line
for nm,x in [('train',t[t.season<=2022]),('test',t[t.season>=2023])]:
    ov=(x.e>0).mean();pu=(x.e==0).mean();print(f"G3 {nm}: n={len(x)} mean total {x.total.mean():.2f} line {x.total_line.mean():.2f} resid {x.e.mean():+.2f}+/-{x.e.std()/np.sqrt(len(x)):.2f} over {ov:.3f} push {pu:.3f} under {(x.e<0).mean():.3f}")
print("   by season resid:",t.groupby('season').e.agg(lambda v:f"{v.mean():+.2f}").to_dict())
# G4 OT
g['ot']=g.overtime.fillna(0).astype(float)>0
for nm,m in [('all',g.spread_line.abs()>=0),('|s|<=3',g.spread_line.abs()<=3),('3<|s|<10',(g.spread_line.abs()>3)&(g.spread_line.abs()<10)),('|s|>=10',g.spread_line.abs()>=10)]:
    x=g[m];print(f"G4 OT {nm}: n={len(x)} {x.ot.mean():.3f}+/-{np.sqrt(x.ot.mean()*(1-x.ot.mean())/len(x)):.3f}")
# G5 home
for nm,x in [('train',g[g.season<=2022]),('test',g[g.season>=2023])]:
    r=x.result-x.spread_line;print(f"G5 {nm}: home win {np.mean(x.result>0):.3f} (ties {np.mean(x.result==0):.3f}) mean margin {x.result.mean():+.2f} mean spread {x.spread_line.mean():+.2f} res {r.mean():+.2f}+/-{r.std()/np.sqrt(len(x)):.2f}  home cover {np.mean(r>0):.3f} push {np.mean(r==0):.3f}")
# G6 div
if 'div_game' in g:
    g['cov']=np.where(g.fav_home,g.result>g.spread_line,g.result<g.spread_line);g['dcov']=np.where(g.fav_home,g.result<g.spread_line,g.result>g.spread_line)
    for nm,x in [('div',g[g.div_game==1]),('nondiv',g[g.div_game==0])]:
        k=x[x.result!=x.spread_line];print(f"G6 {nm}: n={len(k)} dog cover {k.dcov.mean():.3f}+/-{np.sqrt(.25/len(k)):.3f}")
