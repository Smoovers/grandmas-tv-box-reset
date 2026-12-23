"""NFL learn-the-game #6: 4th/3rd-down conversion, 2-pt, sacks (nflverse pbp 2016-2026 REG; train 2016-21, test 2022-26). Arg: dir with pbp<year>.csv.gz.
Guesses written BEFORE running:
1. 4th-down conversion by distance (go-for-it plays): &1 68%, &2 58%, &3 52%, &4-5 45%, &6-9 36%, &10+ 25%.
2. 4th&1 go rate (own 40..opp 40) rose >=15 pts from 2016-18 to 2023-26 while conversion fell <3 pts (teams got braver, not worse).
3. 2-pt attempts convert ~47%; XP ~94%.
4. 3rd-down conversion: &1 65%, &3 48%, &5 40%, &7 33%, &10 25%.
5. Field position matters beyond distance: 4th&2 inside the opp 10 converts >=5 pts worse than at midfield; a logistic with yardline beats distance-only OOT by >=0.002 log loss (game-clustered CI).
6. Sack rate per dropback ~6.5% and falling over the decade.
No market in repo: benchmark = my guesses + distance-only table."""
import sys,glob,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(1)
d=sys.argv[1]
cols=['game_id','season','season_type','down','ydstogo','yardline_100','play_type','fourth_down_converted','fourth_down_failed','third_down_converted','third_down_failed','two_point_attempt','two_point_conv_result','extra_point_attempt','extra_point_result','sack','qb_dropback','penalty']
df=pd.concat([pd.read_csv(f,compression='gzip',usecols=cols,low_memory=False) for f in sorted(glob.glob(d+'/pbp*.csv.gz'))])
df=df[df.season_type=='REG']
def bucket(x,edges):
    return pd.cut(x,edges,labels=False)
f=df[(df.down==4)&((df.fourth_down_converted==1)|(df.fourth_down_failed==1))].copy();f['y']=f.fourth_down_converted
print('G1 4th-down conv by ydstogo (all / test 2022+)')
for lo,hi in [(1,1),(2,2),(3,3),(4,5),(6,9),(10,40)]:
    a=f[(f.ydstogo>=lo)&(f.ydstogo<=hi)];b=a[a.season>=2022]
    print(f' &{lo}-{hi}: {a.y.mean()*100:.1f}% n={len(a)} / test {b.y.mean()*100:.1f}% n={len(b)}')
# G2 go rate on 4th&1 yardline 40..80 (own40=yl100 60; opp40=40) 
a=df[(df.down==4)&(df.ydstogo==1)&(df.yardline_100>=40)&(df.yardline_100<=60)&df.play_type.isin(['run','pass','punt','field_goal'])].copy()
a['go']=a.play_type.isin(['run','pass']).astype(int)
print('G2 4th&1 midfield go rate / conv by period')
for nm,lo,hi in [('2016-18',2016,2018),('2019-22',2019,2022),('2023-26',2023,2026)]:
    x=a[(a.season>=lo)&(a.season<=hi)];g=x[x.go==1]
    c=f[(f.ydstogo==1)&(f.yardline_100>=40)&(f.yardline_100<=60)&(f.season>=lo)&(f.season<=hi)]
    print(f' {nm}: go {x.go.mean()*100:.1f}% (n={len(x)}), conv {c.y.mean()*100:.1f}% (n={len(c)})')
t=df[(df.two_point_attempt==1)];print('G3 2pt conv %.1f%% n=%d; by period'%((t.two_point_conv_result=='success').mean()*100,len(t)),{p:round(t[(t.season>=lo)&(t.season<=hi)].two_point_conv_result.eq('success').mean()*100,1) for p,(lo,hi) in {'16-19':(2016,2019),'20-22':(2020,2022),'23-26':(2023,2026)}.items()})
x=df[df.extra_point_attempt==1];print(' XP good %.1f%% n=%d; 2023+ %.1f%%'%((x.extra_point_result=='good').mean()*100,len(x),(x[x.season>=2023].extra_point_result=='good').mean()*100))
th=df[(df.down==3)&((df.third_down_converted==1)|(df.third_down_failed==1))].copy();th['y']=th.third_down_converted
print('G4 3rd-down conv by ydstogo (all / test)')
for lo,hi in [(1,1),(2,2),(3,3),(4,4),(5,5),(6,7),(8,9),(10,40)]:
    a=th[(th.ydstogo>=lo)&(th.ydstogo<=hi)];b=a[a.season>=2022]
    print(f' &{lo}-{hi}: {a.y.mean()*100:.1f}% n={len(a)} / test {b.y.mean()*100:.1f}%')
print('G5 4th&2 conversion by field zone (all):')
for nm,lo,hi in [('opp 1-10',1,10),('opp 11-30',11,30),('mid 31-69',31,69),('own 70+',70,99)]:
    a=f[(f.ydstogo>=2)&(f.ydstogo<=3)&(f.yardline_100>=lo)&(f.yardline_100<=hi)]
    print(f' {nm}: {a.y.mean()*100:.1f}% n={len(a)}')
def llf(p,y):p=np.clip(p,1e-4,1-1e-4);return -(y*np.log(p)+(1-y)*np.log(1-p))
for nm,dd in [('4th',f),('3rd',th)]:
    dd=dd[dd.yardline_100.notna()&dd.ydstogo.notna()].copy()
    dd['ydc']=dd.ydstogo.clip(upper=15);dd['yl']=dd.yardline_100
    tr=dd[dd.season<=2021];te=dd[dd.season>=2022]
    def X1(z):return np.c_[np.log(z.ydc)]
    def X2(z):return np.c_[np.log(z.ydc),z.yl/100,(z.yl<=10)*1.0,(z.yl<=3)*1.0]
    m1=LogisticRegression(C=100).fit(X1(tr),tr.y);m2=LogisticRegression(C=100).fit(X2(tr),tr.y)
    l1=llf(m1.predict_proba(X1(te))[:,1],te.y.values);l2=llf(m2.predict_proba(X2(te))[:,1],te.y.values)
    diff=l1-l2;g=te.game_id.values;u=np.unique(g);idx={k:np.where(g==k)[0] for k in u}
    bs=[]
    for _ in range(500):
        s=rng.choice(u,len(u));ii=np.concatenate([idx[k] for k in s]);bs.append(diff[ii].mean())
    print(f'G5 {nm}: ll distance-only {l1.mean():.4f} +yardline {l2.mean():.4f} gain {diff.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f} n={len(te)}')
db=df[(df.qb_dropback==1)&(df.penalty!=1)|(df.sack==1)];db=df[df.qb_dropback==1]
print('G6 sack rate per dropback by season:',{int(s):round(g.sack.mean()*100,1) for s,g in db.groupby('season')})
