"""CFB margin-rating model for bowl season. usage: python3 -I wp/cfb_model.py /tmp/cfb   (cs2014..cs2026.parquet from cfbfastR-data schedules)
Online point-margin rating (Elo-style, in points): pred = r_h - r_a + HFA*(not neutral); update on capped margin; season carry-over c; all non-FBS teams pooled as one 'FCS' team.
Tune on seasons <=2021 (walk-forward), TEST on 2022-2026 incl. every bowl/CFP game (predicted before it is played). Benchmarks: home-field only, CFBD pregame Elo."""
import sys, itertools, json, numpy as np, pandas as pd
from scipy.stats import norm
D = sys.argv[1]
S = pd.concat([pd.read_parquet(f"{D}/cs{y}.parquet") for y in range(2014, 2027)])
S = S[S.home_division.notna() & S.away_division.notna()].copy(); S["date"] = pd.to_datetime(S.start_date, utc=True)
S = S.sort_values(["date", "game_id"]).drop_duplicates("game_id").reset_index(drop=True)
S["h"] = np.where(S.home_division == "fbs", S.home_id.astype(str), "FCS"); S["a"] = np.where(S.away_division == "fbs", S.away_id.astype(str), "FCS")
S["post"] = (S.season_type == "postseason") | S.notes.fillna("").str.contains(r"Bowl|College Football Playoff|National Championship", regex=True); S["fbs2"] = (S.home_division == "fbs") & (S.away_division == "fbs")
S["done"] = S.completed & S.home_points.notna(); S["m"] = S.home_points - S.away_points
def run(k=.08, cap=28, c=.7, hfa=2.8, kb=0.0, fcs0=-20., data=S, keep=False):
    R = {"FCS": fcs0}; gp = {}; seas = None; rows = []
    for r in data.itertuples():
        if r.season != seas:
            if seas is not None:
                fb = [v for t, v in R.items() if t != "FCS" and gp.get(t, 0) > 0]; mu = np.mean(fb) if fb else 0
                R = {t: (c * (v - mu) if t != "FCS" else fcs0) for t, v in R.items()}
            gp = {}; seas = r.season
        rh, ra = R.get(r.h, 0.0), R.get(r.a, 0.0); pred = rh - ra + (0 if r.neutral_site else hfa)
        rows.append((r.game_id, r.season, r.post, r.fbs2, min(gp.get(r.h, 0), gp.get(r.a, 0)), pred, r.m if r.done else np.nan, r.h, r.a, r.neutral_site, r.home_pregame_elo, r.away_pregame_elo))
        if r.done:
            mc = max(-cap, min(cap, r.m)); e = mc - pred
            kh = k * (1 + kb / (1 + gp.get(r.h, 0))); ka = k * (1 + kb / (1 + gp.get(r.a, 0)))
            R[r.h] = rh + kh * e; R[r.a] = ra - ka * e; gp[r.h] = gp.get(r.h, 0) + 1; gp[r.a] = gp.get(r.a, 0) + 1
    P = pd.DataFrame(rows, columns=["gid", "season", "post", "fbs2", "gpmin", "pred", "m", "h", "a", "neutral", "eh", "ea"])
    return (P, R) if keep else P
def mae(P, lo, hi, only_post=False, wk=4):
    q = P[(P.season >= lo) & (P.season <= hi) & P.fbs2 & P.m.notna() & (P.gpmin >= wk)]; q = q[q.post] if only_post else q
    return float((q.m - q.pred).abs().mean()), len(q)
# --- tune on <=2021
grid = list(itertools.product([.04, .06, .08, .11], [14, 21, 28, 99], [.5, .65, .8], [2.0, 3.0], [0.0, 2.0]))
res = []
for k, cap, c, hfa, kb in grid:
    P = run(k, cap, c, hfa, kb); res.append((mae(P, 2016, 2021)[0], k, cap, c, hfa, kb))
res.sort(); print("tune MAE (2016-2021 FBS-v-FBS, both teams >=4 games): best 5"); [print("  ", [round(x, 3) if isinstance(x, float) else x for x in r]) for r in res[:5]]
_, k, cap, c, hfa, kb = res[0]; P = run(k, cap, c, hfa, kb)
print("worst of grid", round(res[-1][0], 3), " | home-field-only baseline MAE:", round(float((P[(P.season.between(2016, 2021)) & P.fbs2 & P.m.notna() & (P.gpmin >= 4)].pipe(lambda q: (q.m - np.where(q.neutral, 0, 2.8)).abs().mean()))), 3))
# CFBD Elo benchmark: fit slope on <=2021
q = P[P.season.between(2016, 2021) & P.fbs2 & P.m.notna() & (P.gpmin >= 4) & P.eh.notna()]; x = (q.eh - q.ea).values; b = np.polyfit(x, q.m.values - np.where(q.neutral, 0, 2.8), 1); print("CFBD Elo slope pts per Elo", round(b[0], 4))
P["elo_pred"] = np.where(P.neutral, 0, 2.8) + b[0] * (P.eh - P.ea) + b[1]
# blend weight tuned on <=2021
tq = P[P.season.between(2016, 2021) & P.fbs2 & P.m.notna() & (P.gpmin >= 4) & P.elo_pred.notna()]; bl = min(((tq.m - (a * tq.pred + (1 - a) * tq.elo_pred)).abs().mean(), a) for a in np.linspace(0, 1, 11)); print("blend weight on mine (tuned <=2021):", bl[1])
P["blend"] = bl[1] * P.pred + (1 - bl[1]) * P.elo_pred
sd_tune = float((tq.m - tq.pred).std()); print("residual sd (tune)", round(sd_tune, 2))
def rep(lo, hi, only_post, name):
    q = P[P.season.between(lo, hi) & P.fbs2 & P.m.notna() & (P.gpmin >= 4) & P.elo_pred.notna()]; q = q[q.post] if only_post else q
    out = {}
    for n in ("pred", "elo_pred", "blend"):
        e = (q.m - q[n]); w = (q.m > 0).astype(float); p = norm.cdf(q[n] / sd_tune); ll = -(w * np.log(np.clip(p, 1e-4, 1)) + (1 - w) * np.log(np.clip(1 - p, 1e-4, 1))); out[n] = (e.abs().mean(), np.sqrt((e ** 2).mean()), ll.mean(), ((p > .5) == (w == 1)).mean())
    print(f"\n{name}  n={len(q)}   [MAE, RMSE, win logloss, winner hit]"); [print(f"  {n:9s}", [round(float(v), 3) for v in out[n]]) for n in out]
    return q
rep(2022, 2026, False, "TEST 2022-2026 all FBS-v-FBS games"); qb = rep(2022, 2026, True, "TEST 2022-2026 bowl + CFP games only")
rep(2016, 2021, True, "(tuned period, for reference) bowls 2016-2021")
# bowl-specific: slope / bias / sd, bootstrapped by game
for nm, col in (("mine", "pred"), ("blend", "blend")):
    y, xx = qb.m.values, qb[col].values; sl = np.polyfit(xx, y, 1); rng = np.random.default_rng(0); bs = [np.polyfit(xx[i], y[i], 1)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    print(f"bowl calibration {nm}: slope {sl[0]:.2f} [{np.percentile(bs, 2.5):.2f},{np.percentile(bs, 97.5):.2f}] intercept {sl[1]:+.2f}; residual sd {np.std(y - xx):.1f} vs regular-season {sd_tune:.1f}")
Pf, Rf = run(k, cap, c, hfa, kb, keep=True)
json.dump(dict(params=dict(k=k, cap=cap, c=c, hfa=hfa, kb=kb), blend=bl[1], elo_b=list(b), sd=sd_tune), open("data/cfb_params.json", "w"))
Pf["elo_pred"] = np.where(Pf.neutral, 0, 2.8) + b[0] * (Pf.eh - Pf.ea) + b[1]; Pf["blend"] = bl[1] * Pf.pred + (1 - bl[1]) * Pf.elo_pred
Pf.to_pickle("/tmp/cfb/preds.pkl"); json.dump(Rf, open("/tmp/cfb/ratings_end.json", "w")); print("saved")
