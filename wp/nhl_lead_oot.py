"""NHL in-game lead-holding vs live nhl_wp, 2024-25..2026-27 reg season, from goal timelines (sportsdataverse raw json 'scoring').
Usage: nhl_lead_oot.py <sched dir with nhl_schedule_YYYY.parquet> <out json cache>
GUESSES written BEFORE running (cycle 10, 2026-12-22):
 1. Leader by 1 wins: 10 min left ~82%, 5 min ~87%, 2 min ~92%. Leader by 2 at 10 min ~95%.
 2. Tied with 10 min left: home wins ~52% and ~45% of those still reach OT/SO.
 3. nhl_wp (live joblib) is within 2 pts of the real rate at every snapshot, except it is too confident for 1-goal leads after P1.
 4. Home leaders hold the lead the same as away leaders (within 2 pts).
 5. A table fit on 2024-25 does NOT beat nhl_wp out of time by more than 0.003 log loss.
 6. Trailing by 1 with 2 min left: trailer ties-or-wins ~13%.
"""
import sys, os, json, math, numpy as np, pandas as pd, requests, joblib
from concurrent.futures import ThreadPoolExecutor
D, CACHE = sys.argv[1], sys.argv[2]
S = pd.concat([pd.read_parquet(f"{D}/nhl_schedule_{y}.parquet") for y in (2025, 2026, 2027) if os.path.exists(f"{D}/nhl_schedule_{y}.parquet")])
S = S[S.game_type == "R"].dropna(subset=["home_score"]).drop_duplicates("game_id")
print("schedule games", len(S), S.season.value_counts().to_dict())
def get(g):
    for _ in range(3):
        try:
            d = requests.get(f"https://raw.githubusercontent.com/sportsdataverse/fastRhockey-nhl-raw/main/nhl/json/final/{g}.json", timeout=60).json()
            goals = []
            for p in d.get("scoring", []):
                pn = p["periodDescriptor"]["number"]; pt = p["periodDescriptor"]["periodType"]
                for x in p["goals"]:
                    mm, ss = x["timeInPeriod"].split(":"); goals.append((pn, pt, int(mm) * 60 + int(ss), x["homeScore"], x["awayScore"], x.get("strength"), x.get("goalModifier")))
            ls = d["linescore"]["byPeriod"]; last = ls[-1]["periodDescriptor"]["periodType"]
            return int(g), dict(goals=goals, last=last)
        except Exception: pass
    return int(g), None
if os.path.exists(CACHE): R = {int(k): v for k, v in json.load(open(CACHE)).items()}
else:
    with ThreadPoolExecutor(32) as ex: R = dict(ex.map(get, S.game_id.tolist()))
    json.dump(R, open(CACHE, "w"))
print("fetched ok", sum(v is not None for v in R.values()))
# snapshots: elapsed regulation seconds
SN = {"endP1": 1200, "endP2": 2400, "10min": 3000, "5min": 3300, "2min": 3480}
rows = []
for r in S.itertuples():
    v = R.get(int(r.game_id))
    if not v: continue
    gl = [g for g in v["goals"] if g[1] == "REG"]
    hw = int(r.home_score > r.away_score); ot = int(v["last"] in ("OT", "SO"))
    for nm, T in SN.items():
        h = a = 0
        for pn, pt, s, hs, as_, st, mod in gl:
            if (pn - 1) * 1200 + s <= T: h, a = hs, as_
            else: break
        # 'goals tied/with n goals after T' for empty net chase
        rows.append(dict(gid=r.game_id, season=r.season, snap=nm, T=T, sd=h - a, hw=hw, ot=ot))
X = pd.DataFrame(rows); print("snapshots", len(X), "games", X.gid.nunique())
def ci(x):
    return f"{x.mean()*100:.1f}% (n={len(x)}, +/-{1.96*math.sqrt(max(x.mean()*(1-x.mean()),1e-9)/max(len(x),1))*100:.1f})"
print("\n== G1/G6 lead holding (leader's win%, all seasons) ==")
for nm in SN:
    for k in (1, 2, 3):
        g = X[(X.snap == nm) & (X.sd.abs() == k)]
        if len(g): lw = np.where(g.sd > 0, g.hw, 1 - g.hw); print(f" {nm:6s} lead {k}: {ci(pd.Series(lw))}")
print("\n== G2 tied: home win% and share reaching OT/SO ==")
for nm in SN:
    g = X[(X.snap == nm) & (X.sd == 0)]; print(f" {nm}: n={len(g)} home win {ci(g.hw)} went OT/SO {ci(g.ot)}")
print("\n== G4 home vs away leaders (lead 1, 2) ==")
for nm in ("endP2", "10min", "5min", "2min"):
    for k in (1, 2):
        g = X[(X.snap == nm) & (X.sd.abs() == k)]; hl = g[g.sd > 0].hw; al = 1 - g[g.sd < 0].hw
        print(f" {nm} lead {k}: home leader {ci(hl)} | away leader {ci(al)}")
print("\n== G6 trailer by 1 ties-or-wins (=1-leader hold), by 2min:", end=" ")
g = X[(X.snap == "2min") & (X.sd.abs() == 1)]; print(f"{1-np.where(g.sd>0,g.hw,1-g.hw).mean():.3f} n={len(g)}")
# model comparison: nhl_wp vs table fit on 2024-25, test 2025-26+
M = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nhl_wp.joblib")); model, feats = M["model"], M["feats"]
def feat(df):
    sec = 3600 - df["T"]; per = np.minimum(np.ceil(df["T"] / 1200).clip(lower=1), 3)
    return pd.DataFrame(dict(sd=df.sd, sec=sec, ot=0, sk_diff=0, period=per, sd_sqrt=df.sd / np.sqrt(sec + 60)))[feats]
X["p_wp"] = model.predict_proba(feat(X))[:, 1]
tr = X[X.season <= 20242025] if X.season.max() > 3000 else X[X.season <= 2025]
te = X[X.season > tr.season.max()]
print("\ntrain seasons", sorted(tr.season.unique()), "test seasons", sorted(te.season.unique()), "test games", te.gid.nunique())
tab = tr.assign(c=tr.sd.clip(-3, 3)).groupby(["snap", "c"]).hw.agg(["sum", "count"])
def ptab(df):
    out = []
    for s, c in zip(df.snap, df.sd.clip(-3, 3)):
        if (s, c) in tab.index: k, n = tab.loc[(s, c)]; out.append((k + 1) / (n + 2))
        else: out.append(0.5)
    return np.array(out)
te = te.assign(p_tab=ptab(te))
def ll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
rng = np.random.default_rng(0); gids = te.gid.unique()
print("\n== G3/G5: nhl_wp vs 2024-25 table, test log loss (table minus wp; negative = table better), game-bootstrap CI ==")
for nm in SN:
    g = te[te.snap == nm]; d = ll(g.p_tab.values, g.hw.values) - ll(g.p_wp.values, g.hw.values)
    bs = [] ; gg = g.reset_index(drop=True); idx = gg.groupby("gid").indices; keys = list(idx)
    for _ in range(400):
        pick = rng.choice(len(keys), len(keys)); ii = np.concatenate([idx[keys[j]] for j in pick]); bs.append(d[ii].mean())
    print(f" {nm:6s} wp {ll(g.p_wp.values,g.hw.values).mean():.4f} table {ll(g.p_tab.values,g.hw.values).mean():.4f} diff {d.mean():+.4f} CI {np.percentile(bs,2.5):+.4f}..{np.percentile(bs,97.5):+.4f}")
print("\n== nhl_wp said vs actual, test (leader perspective) ==")
for nm in SN:
    for k in (1, 2, 3):
        g = te[(te.snap == nm) & (te.sd.abs() == k)]
        if len(g) < 20: continue
        pw = np.where(g.sd > 0, g.p_wp, 1 - g.p_wp); lw = np.where(g.sd > 0, g.hw, 1 - g.hw)
        print(f" {nm:6s} lead {k}: wp said {pw.mean()*100:.1f}% actual {lw.mean()*100:.1f}% (n={len(g)}, SE {math.sqrt(lw.mean()*(1-lw.mean())/len(g))*100:.1f})")
