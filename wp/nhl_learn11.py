"""NHL cycle 40 learn-the-game: regulation ties vs independent Poisson, period-to-period goal correlation, month/weekday effects, scoring by score state entering P3.
Usage: nhl_learn11.py <goals json.gz> <sched dir with s2022..s2027.parquet>   (reg season 2024-25..2026-27; train 2024-25, test 2025-26+; bootstrap clustered by game)
GUESSES written BEFORE running (2026-12-23 cycle 40):
 1. Real tied-after-60 rate is >= 1.15x what independent Poisson home/away goals (league means) predict (late pulled-goalie equalizers). NBA analog was 1.8x.
 2. Goals in P1/P2/P3 are slightly NEGATIVELY correlated across periods (each corr between -0.10 and 0), which is why the game total is underdispersed (var/mean .85).
 3. Scoring by month is flat: Oct-Nov vs Feb-Mar goals/game within 0.15.
 4. Weekday does not matter: home win% within 3 pts and total goals within 0.3 of average on every weekday (n>=400 each).
 5. P(tied after 2 periods) is >= 1.10x the independent-Poisson prediction (same pull-and-equalize logic does not apply, so maybe only ~1.0x: say it is NOT bigger than the 60-min ratio).
 6. P3 total goals are lowest when the game is tied entering P3 and highest when up 1 (trailer pulls goalie / leader gets EN).
Market: no NHL odds in repo, so the comparison is guess vs result, and the independent-Poisson 'market-free baseline' vs real.
"""
import sys, json, gzip, numpy as np, pandas as pd
from scipy.stats import skellam, poisson
R = {int(k): v for k, v in json.load(gzip.open(sys.argv[1])).items() if v}
S = pd.concat([pd.read_parquet(f"{sys.argv[2]}/s{y}.parquet", columns=["game_id","game_type","game_date"]) for y in range(2025,2028)]).drop_duplicates("game_id")
S["date"] = pd.to_datetime(S.game_date); dt = dict(zip(S.game_id.astype(int), S.date))
rows = []
for g, v in R.items():
    if v["last"] not in ("REG","OT","SO") : continue
    P = np.zeros((3,2)); 
    for x in v["goals"]:
        if x[1] != "REG": continue
        p = x[0]-1
        if p > 2: continue
        # x[3], x[4] = running home, away score
    # per-period goals home/away by running score diffs
    h=a=0
    for x in sorted([x for x in v["goals"] if x[1]=="REG"], key=lambda z:(z[0],z[2])):
        p=x[0]-1
        if x[3]>h: P[p,0]+=1
        if x[4]>a: P[p,1]+=1
        h,a=x[3],x[4]
    rows.append(dict(g=g, season=v["season"], date=dt.get(g), h1=P[0,0],a1=P[0,1],h2=P[1,0],a2=P[1,1],h3=P[2,0],a3=P[2,1], hs=h, as_=a, ot=int(v["last"]!="REG"), home_win=int(v["hs"]>v["as_"])))
D = pd.DataFrame(rows); D["train"] = D.season <= 2025   # season label 2025 = 2024-25
D["date"] = pd.to_datetime(D.date)
D["hreg"]=D.h1+D.h2+D.h3; D["areg"]=D.a1+D.a2+D.a3
print("games", len(D), "train", D.train.sum(), "test", (~D.train).sum(), "| reg goals/game", round((D.hreg+D.areg).mean(),3), "reg-score consistency (hs==hreg for non-OT)", float(((D.hreg==D.hs)|(D.ot==1)).mean()))
D["tie60"] = (D.hreg==D.areg).astype(int); D["tie40"]=((D.h1+D.h2)==(D.a1+D.a2)).astype(int)
rng = np.random.default_rng(0)
def ratio_boot(d, col, kfun, B=1000):
    gm = d.groupby("g")[col].first()  # games unique already
    idx = np.arange(len(d)); out=[]
    for _ in range(B):
        s = d.iloc[rng.integers(0,len(d),len(d))]; out.append(s[col].mean()/kfun(s))
    return np.percentile(out,[2.5,97.5])
def sk(d, hm, am): return skellam.pmf(0, hm, am)
print("\n[1] tied after 60 vs independent Poisson (season-level league mean per side)")
for nm, d in (("train 24-25", D[D.train]), ("test 25-26+", D[~D.train])):
    pred = np.mean([skellam.pmf(0, d.hreg.mean(), d.areg.mean())]); obs = d.tie60.mean()
    lo,hi = ratio_boot(d,"tie60", lambda s: skellam.pmf(0, s.hreg.mean(), s.areg.mean()))
    print(f" {nm}: n={len(d)} obs {obs:.3f} Poisson {pred:.3f} ratio {obs/pred:.2f} CI {lo:.2f}..{hi:.2f}; OT/SO share {d.ot.mean():.3f}")
print("\n[5] tied after 40")
for nm, d in (("train", D[D.train]), ("test", D[~D.train])):
    h=(d.h1+d.h2).mean(); a=(d.a1+d.a2).mean(); pred=skellam.pmf(0,h,a); obs=d.tie40.mean()
    lo,hi = ratio_boot(d,"tie40", lambda s: skellam.pmf(0,(s.h1+s.h2).mean(),(s.a1+s.a2).mean()))
    print(f" {nm}: obs {obs:.3f} Poisson {pred:.3f} ratio {obs/pred:.2f} CI {lo:.2f}..{hi:.2f}")
print("\n[2] period total-goal correlations (all games, and by half)")
D["t1"]=D.h1+D.a1; D["t2"]=D.h2+D.a2; D["t3"]=D.h3+D.a3
for nm, d in (("train", D[D.train]), ("test", D[~D.train]), ("all", D)):
    c = d[["t1","t2","t3"]].corr().values; print(f" {nm}: P1-P2 {c[0,1]:+.3f} P2-P3 {c[1,2]:+.3f} P1-P3 {c[0,2]:+.3f}  var/mean of each period:", [round(d[k].var()/d[k].mean(),3) for k in ("t1","t2","t3")], "means", [round(d[k].mean(),3) for k in ("t1","t2","t3")])
# SE of corr ~ 1/sqrt(n)
print(" corr SE ~", round(1/np.sqrt(len(D)),3))
print("\n[3] goals/game by month (reg score)")
D["tot"]=D.hreg+D.areg; D["mo"]=D.date.dt.month
print(D.groupby("mo").agg(n=("tot","size"), tot=("tot","mean"), hw=("home_win","mean")).round(3).to_string())
fa = D[D.mo.isin([10,11])].tot; fb = D[D.mo.isin([2,3])].tot; print(f" Oct-Nov {fa.mean():.3f} (n={len(fa)}) vs Feb-Mar {fb.mean():.3f} (n={len(fb)}) diff {fa.mean()-fb.mean():+.3f} se {np.sqrt(fa.var()/len(fa)+fb.var()/len(fb)):.3f}")
print("\n[4] weekday")
D["wd"]=D.date.dt.dayofweek
w=D.groupby("wd").agg(n=("tot","size"), tot=("tot","mean"), hw=("home_win","mean")).round(3); w["se_hw"]=np.sqrt(.25/w.n).round(3); print(w.to_string())
print("\n[6] P3 total goals by margin entering P3 (home minus away after 2)")
D["m2"]=(D.h1+D.h2)-(D.a1+D.a2); D["ab"]=D.m2.abs().clip(upper=3)
r=D.groupby("ab").agg(n=("t3","size"), p3goals=("t3","mean")).round(3); r["se"]=(D.groupby("ab").t3.std()/np.sqrt(r.n)).round(3); print(r.to_string())
r2=D.groupby(["train","ab"]).t3.agg(["size","mean"]).round(3); print(r2.to_string())
print("\n[1b] tie rate by season-label + margin variance check")
D["m60"]=D.hreg-D.areg
for s,d in D.groupby("season"):
    print(f" season {s}: n={len(d)} tie60 {d.tie60.mean():.3f} Poisson {skellam.pmf(0,d.hreg.mean(),d.areg.mean()):.3f} var(margin) {d.m60.var():.2f} vs Poisson {d.hreg.mean()+d.areg.mean():.2f}; goals/g {d.tot.mean():.2f}")
# normal-approx tie prob using the actual margin variance (lattice width 1)
for nm,d in (("train",D[D.train]),("test",D[~D.train])):
    v=d.m60.var(); mu=d.m60.mean(); from scipy.stats import norm
    print(f" {nm}: normal-with-real-var tie {norm.cdf(.5,mu,v**.5)-norm.cdf(-.5,mu,v**.5):.3f} obs {d.tie60.mean():.3f}")
print(" margin pmf (test) obs vs Poisson:", {k: (round((D[~D.train].m60==k).mean(),3), round(skellam.pmf(k,D[~D.train].hreg.mean(),D[~D.train].areg.mean()),3)) for k in range(-3,4)})
