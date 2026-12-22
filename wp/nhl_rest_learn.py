"""NHL rest / back-to-back / home ice learn-the-game, reg season 2022-23..2026-27 (sportsdataverse nhl_schedule parquet).
Usage: nhl_rest_learn.py <dir with nhl_schedule_YYYY.parquet>   train = through 2024-25 (season 2025), test = 2025-26 + 2026-27
GUESSES written BEFORE running (cycle 14, 2026-12-22):
 1. B2B (played yesterday) costs ~0.12 goals of margin vs rating-expected (~3-4 pts win prob).
 2. Home ice ~ +0.25 goals / home win ~54-55% (OT/SO incl).
 3. B2B hurts the same at home and away (NHL NBA-style: no road-specific penalty).
 4. 3 games in 4 nights adds a further small penalty (~-0.05 goals), likely noise.
 5. Rest flags do NOT improve out-of-time win-prob log loss by >0.001 (CI includes 0).
 6. ~23% of regulation-tied games end OT/SO; home wins ~51% of those; total goals ~6.1/game, flat across seasons.
"""
import sys, math, numpy as np, pandas as pd
D = sys.argv[1]
S = pd.concat([pd.read_parquet(f"{D}/s{y}.parquet") for y in (2023, 2024, 2025, 2026, 2027)])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
S["date"] = pd.to_datetime(S.game_date); S = S.sort_values(["date", "game_id"]).reset_index(drop=True)
S["margin"] = S.home_score - S.away_score; S["hw"] = (S.margin > 0).astype(int)
print("games", len(S), S.season.value_counts().sort_index().to_dict())
# OT/SO detect from linescore? use margin==+-1 as proxy only; skip
# rolling shrunk rating
K = 10; PRI = 0.7
tot = {}; gp = {}; lastd = {}; hist = {}; prev = {}
seas = None; rows = []
for r in S.itertuples():
    if r.season != seas:
        prev = {t: tot[t] / gp[t] for t in tot if gp[t] >= 20}
        tot = {}; gp = {}; seas = r.season
    def rating(t): return (tot.get(t, 0) + K * PRI * prev.get(t, 0)) / (gp.get(t, 0) + K)
    def rest(t):
        d = hist.get(t, [])
        gap = (r.date - d[-1]).days if d else 9
        n4 = sum(1 for x in d[-3:] if (r.date - x).days <= 3)  # games in prior 3 days incl -> 3in4 if >=2
        return gap, n4
    hg, hn = rest(r.home_team_abbr); ag, an = rest(r.away_team_abbr)
    rows.append(dict(season=r.season, hw=r.hw, margin=r.margin, rd=rating(r.home_team_abbr) - rating(r.away_team_abbr),
                     hb2b=int(hg == 1), ab2b=int(ag == 1), h3=int(hn >= 2), a3=int(an >= 2), hgp=gp.get(r.home_team_abbr, 0), agp=gp.get(r.away_team_abbr, 0),
                     tot=r.home_score + r.away_score, hr=hg, ar=ag))
    for t, g in ((r.home_team_abbr, r.margin), (r.away_team_abbr, -r.margin)):
        tot[t] = tot.get(t, 0) + g; gp[t] = gp.get(t, 0) + 1; hist.setdefault(t, []).append(r.date)
X = pd.DataFrame(rows)
X = X[(X.hgp >= 8) & (X.agp >= 8)]
tr = X[X.season <= 2025]; te = X[X.season >= 2026]
tr = tr[tr.season >= 2024]  # 2023 = warm-up (no prior season)
print("train", len(tr), "test", len(te))
def ols(df, cols):
    A = np.column_stack([np.ones(len(df))] + [df[c] for c in cols]); y = df.margin.values
    b, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ b; s2 = res @ res / (len(y) - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A))); return b, se
for nm, df in (("train", tr), ("test", te), ("all", pd.concat([tr, te]))):
    df = df.copy(); df["b2bd"] = df.hb2b - df.ab2b; df["d3"] = df.h3 - df.a3
    b, se = ols(df, ["rd", "hb2b", "ab2b", "h3", "a3"])
    print(f"\n[{nm}] n={len(df)} margin ~ 1 + rd + hB2B + aB2B + h3in4 + a3in4")
    for c, bb, ss in zip(["home_int", "rd", "hB2B", "aB2B", "h3in4", "a3in4"], b, se): print(f"  {c:8s} {bb:+.3f} +/-{1.96*ss:.3f}")
    print(f"  home win {df.hw.mean():.3f}  total goals {df.tot.mean():.2f}  n b2b home {df.hb2b.sum()} away {df.ab2b.sum()} both {(df.hb2b&df.ab2b).sum()}")
    for g, d in df.groupby("season"): print(f"   season {g} home win {d.hw.mean():.3f} (n={len(d)}) tot {d.tot.mean():.2f}")
# win-prob logistic: rating only vs + rest flags, fit train, score test
from sklearn.linear_model import LogisticRegression
def feats(df, rest): 
    c = [df.rd]
    if rest: c += [df.hb2b - df.ab2b, df.h3 - df.a3]
    return np.column_stack(c)
def ll(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
res = {}
for rest in (False, True):
    m = LogisticRegression(C=1e6).fit(feats(tr, rest), tr.hw); p = m.predict_proba(feats(te, rest))[:, 1]; res[rest] = (ll(te.hw.values, p), p)
    print(f"\nrest={rest} coef {m.coef_.round(3)} int {m.intercept_.round(3)} test logloss {res[rest][0].mean():.4f} brier {((p-te.hw)**2).mean():.4f}")
d = res[False][0] - res[True][0]; print(f"logloss gain from rest flags {d.mean():+.4f} (CI {d.mean()-1.96*d.std()/math.sqrt(len(d)):+.4f}..{d.mean()+1.96*d.std()/math.sqrt(len(d)):+.4f})")
# calibration of rating-only by decile on test
p = res[False][1]; q = pd.qcut(p, 5, duplicates="drop"); print(pd.DataFrame(dict(p=p, y=te.hw.values, q=q)).groupby("q", observed=True).agg(pred=("p", "mean"), act=("y", "mean"), n=("y", "size")).round(3))
# G6 margin==1 share (OT/SO proxy) 
al = pd.concat([tr, te]); print("share of games decided by exactly 1 goal", (al.margin.abs() == 1).mean().round(3), " home win in those", al[al.margin.abs() == 1].hw.mean().round(3))
