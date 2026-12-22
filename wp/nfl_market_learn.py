"""NFL learn-the-game #3 vs the CLOSING MARKET (nfldata games.csv has closing spread + moneylines). Args: datadir (games.csv, inj_YYYY.csv).
Guesses written BEFORE running:
1. Closing moneyline (devigged) and a normal(spread, sigma) win prob tie within 0.002 log loss out of time; both calibrated within 2 pts in every bucket.
2. Heavy favourites (devig p>=0.80) win ~1-2 pts MORE than priced (favourite-longshot bias, same as soccer not-lose).
3. Starting QB listed Out/Doubtful (QB position, final report) -> result vs spread ~0 (market already prices it).
4. Out/Doubtful count differential at OL/DL/CB (beyond what line shows) has zero slope on result-minus-spread.
5. Short rest (<=6d) / bye (>=10d) vs opponent: result vs spread ~0.
6. Margin exactly 3 happens ~8% of games and exactly 7 ~6% (normal would say ~2.9%/2.7%): key numbers are real.
Train 2018-22, test 2023-26 reg season."""
import sys,glob,numpy as np,pandas as pd
from scipy.stats import norm
D=sys.argv[1];rng=np.random.default_rng(1)
g=pd.read_csv(f"{D}/games.csv");g=g[(g.season>=2018)&(g.game_type=='REG')&g.result.notna()&g.spread_line.notna()].copy()
def ml(m):return np.where(m<0,-m/(-m+100),100/(m+100))
g['ph']=ml(g.home_moneyline);g['pa']=ml(g.away_moneyline);ok=g.ph.notna()&g.pa.notna()
g['pml']=g.ph/(g.ph+g.pa);g['y']=(g.result>0).astype(float);g.loc[g.result==0,'y']=.5
tr=g[g.season<=2022];te=g[g.season>=2023]
def ll(p,y):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
# sigma fit
best=min(np.arange(11,16,.1),key=lambda s:ll(norm.cdf((tr.spread_line+0)/s),tr.y).mean())
# spread_line = home favoured pts; home margin ~ N(spread, s); allow home-tie as half
g['psp']=norm.cdf(g.spread_line/best);te=g[g.season>=2023];tm=te[te.pml.notna()]
print(f"sigma {best:.1f}  test n={len(tm)} games")
d=(ll(tm.pml,tm.y)-ll(tm.psp,tm.y)).values
def ci(a,B=2000):
    m=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(B)];return a.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
print("G1 logloss ML minus spread-normal: %.4f (%.4f..%.4f); ML %.4f spread %.4f"%(*ci(d),ll(tm.pml,tm.y).mean(),ll(tm.psp,tm.y).mean()))
print("Brier ML %.4f spread %.4f"%(((tm.pml-tm.y)**2).mean(),((tm.psp-tm.y)**2).mean()))
# calibration of favourite side (both sides stacked, p>=.5 side)
def cal(df,pc,label):
    f=pd.concat([pd.DataFrame({'p':df[pc],'y':df.y}),pd.DataFrame({'p':1-df[pc],'y':1-df.y})]);f=f[f.p>=.5]
    f['b']=pd.cut(f.p,[.5,.6,.7,.8,.9,1.0]);r=f.groupby('b',observed=True).apply(lambda x:pd.Series(dict(n=len(x),said=x.p.mean(),hit=x.y.mean(),se=np.sqrt(x.y.mean()*(1-x.y.mean())/len(x)))),include_groups=False)
    print(label);print(r.round(3).to_string())
cal(tm,'pml','G1/2 calibration, closing ML devig (test, favourite side)');cal(tm,'psp','calibration, spread-normal')
hv=pd.concat([pd.DataFrame({'p':tm.pml,'y':tm.y}),pd.DataFrame({'p':1-tm.pml,'y':1-tm.y})]);hv=hv[hv.p>=.8]
print("G2 p>=.8 n=%d said %.3f hit %.3f  (+/-%.3f)"%(len(hv),hv.p.mean(),hv.y.mean(),np.sqrt(hv.y.mean()*(1-hv.y.mean())/len(hv))))
# also train for consistency
hv2=pd.concat([pd.DataFrame({'p':tr.pml,'y':tr.y}),pd.DataFrame({'p':1-tr.pml,'y':1-tr.y})]);hv2=hv2[hv2.p>=.8]
print("   train p>=.8 n=%d said %.3f hit %.3f"%(len(hv2),hv2.p.mean(),hv2.y.mean()))
# residual vs spread, home perspective
g['res']=g.result-g.spread_line;te=g[g.season>=2023].copy()
inj=pd.concat([pd.read_csv(f)for f in sorted(glob.glob(f"{D}/inj_*.csv"))]);inj=inj[inj.game_type=='REG']
out=inj[inj.report_status.isin(['Out','Doubtful'])]
def cnt(pos):
    x=out[out.position.isin(pos)].groupby(['season','week','team']).size().rename('n').reset_index();return x
def attach(df,pos,name):
    x=cnt(pos);
    for s in ('home','away'):
        df=df.merge(x.rename(columns={'team':s+'_team','n':f'{name}_{s}'}),on=['season','week',s+'_team'],how='left')
        df[f'{name}_{s}']=df[f'{name}_{s}'].fillna(0)
    df[name+'_d']=df[name+'_home']-df[name+'_away'];return df
te=attach(te,['QB'],'qb');te=attach(te,['T','G','C','OT','OG','OL'],'ol');te=attach(te,['DE','DT','DL','NT'],'dl');te=attach(te,['CB','DB'],'cb')
a=te[te.qb_home>0];b=te[te.qb_away>0]
print("G3 home QB Out/Dbt: n=%d res(home-spread) %.2f +/-%.2f ; away QB Out/Dbt n=%d res %.2f +/-%.2f"%(len(a),a.res.mean(),a.res.std()/np.sqrt(len(a)),len(b),b.res.mean(),b.res.std()/np.sqrt(len(b))))
for n in ('ol','dl','cb'):
    X=te[n+'_d'];sl=np.polyfit(X,te.res,1)[0];bs=[np.polyfit(X.values[i],te.res.values[i],1)[0] for i in (rng.integers(0,len(te),len(te)) for _ in range(1000))]
    print(f"G4 {n} out-diff slope on res: {sl:+.3f} pts per extra Out (CI {np.percentile(bs,2.5):+.3f}..{np.percentile(bs,97.5):+.3f}) n={len(te)} mean count/team {te[n+'_home'].mean():.2f}")
te['hs']=te.home_rest<=6;te['as']=te.away_rest<=6;te['hb']=te.home_rest>=10;te['ab']=te.away_rest>=10
for nm,m in [('home short',te.hs&~te['as']),('away short',te['as']&~te.hs),('home bye',te.hb&~te.ab),('away bye',te.ab&~te.hb)]:
    x=te[m];print(f"G5 {nm}: n={len(x)} res {x.res.mean():+.2f} +/-{x.res.std()/np.sqrt(len(x)):.2f}")
gg=g[g.season>=2018];ab=gg.result.abs()
for k in (3,7,6,10,1,14):print(f"G6 margin exactly {k}: {100*(ab==k).mean():.1f}% (normal sigma {best:.1f}: {100*(norm.cdf((k+.5)/best)-norm.cdf((k-.5)/best))*2:.1f}%)")
print("ATS home-dog covers:",(lambda x:f"{(x.res>0).mean():.3f} n={len(x)}")(te[te.spread_line<0]),"home fav:",(lambda x:f"{(x.res>0).mean():.3f} n={len(x)}")(te[te.spread_line>0]))
