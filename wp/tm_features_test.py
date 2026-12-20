"""Out-of-time test: do Transfermarkt lineup/formation/manager features add information beyond Elo? (results only, no odds)"""
import sys, math, numpy as np, pandas as pd
from collections import defaultdict, deque
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
g = pd.read_csv("data/tm/games.csv.gz"); g = g.dropna(subset=["home_club_goals", "away_club_goals"]); g["date"] = pd.to_datetime(g.date); g = g.sort_values(["date", "game_id"]).reset_index(drop=True)
L = pd.read_csv("data/tm/lineups.csv.gz"); L = L[L.type == "starting_lineup"]
starters = L.groupby(["game_id", "club_id"]).player_id.apply(set).to_dict()
elo = defaultdict(lambda: 1500.0); hist = defaultdict(lambda: deque(maxlen=10)); mgr = defaultdict(lambda: deque(maxlen=20)); mten = defaultdict(int); last = {}
def absence(club, st):
    h = hist[club]
    if len(h) < 5 or not st: return 0.0
    cnt = defaultdict(int)
    for s in h:
        for p in s: cnt[p] += 1
    top = sorted(cnt.items(), key=lambda x: -x[1])[:11]; tot = sum(c for _, c in top)
    return sum(c for p, c in top if p not in st) / tot if tot else 0.0
def fam(f):
    try: d = str(f).split("-")[0]; return {"3": "3b", "4": "4b", "5": "5b"}.get(d, "o")
    except Exception: return "o"
rows = []
for r in g.itertuples():
    h, a = r.home_club_id, r.away_club_id; sh, sa = starters.get((r.game_id, h)), starters.get((r.game_id, a))
    mh, ma = r.home_club_manager_name, r.away_club_manager_name
    ph = np.mean(mgr[mh]) if len(mgr[mh]) >= 5 else 1.35; pa = np.mean(mgr[ma]) if len(mgr[ma]) >= 5 else 1.35
    rh = (r.date - last[h]).days if h in last else 7; ra = (r.date - last[a]).days if a in last else 7
    y = 0 if r.home_club_goals > r.away_club_goals else (1 if r.home_club_goals == r.away_club_goals else 2)
    rows.append(dict(date=r.date, y=y, ed=elo[h] - elo[a] + 60, absd=absence(h, sh) - absence(a, sa) if sh and sa else 0.0, has=1.0 if sh and sa else 0.0,
                     mgrd=ph - pa, newh=float(mten[mh] < 6), newa=float(mten[ma] < 6), restd=min(rh, 10) - min(ra, 10),
                     h3=float(fam(r.home_club_formation) == "3b"), a3=float(fam(r.away_club_formation) == "3b"), h5=float(fam(r.home_club_formation) == "5b"), a5=float(fam(r.away_club_formation) == "5b")))
    gd = r.home_club_goals - r.away_club_goals; e = 1 / (1 + 10 ** (-(elo[h] - elo[a] + 60) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[h] += k * (s - e); elo[a] -= k * (s - e)
    if sh: hist[h].append(sh)
    if sa: hist[a].append(sa)
    mgr[mh].append(3 if gd > 0 else (1 if gd == 0 else 0)); mgr[ma].append(3 if gd < 0 else (1 if gd == 0 else 0)); mten[mh] += 1; mten[ma] += 1; last[h] = last[a] = r.date
D = pd.DataFrame(rows); tr = D[D.date < "2023-07-01"]; te = D[D.date >= "2023-07-01"]; print("train", len(tr), "test", len(te))
sets = {"base rate": [], "elo": ["ed"], "elo+absence": ["ed", "absd"], "elo+manager": ["ed", "mgrd", "newh", "newa"], "elo+formation": ["ed", "h3", "a3", "h5", "a5"], "elo+rest": ["ed", "restd"], "elo+all": ["ed", "absd", "mgrd", "newh", "newa", "h3", "a3", "h5", "a5", "restd"]}
base = None
for n, f in sets.items():
    if not f: p = np.tile(np.bincount(tr.y, minlength=3) / len(tr), (len(te), 1))
    else:
        m = LogisticRegression(C=1.0, max_iter=500).fit(tr[f] / (tr[f].std() + 1e-9), tr.y); p = m.predict_proba(te[f] / (tr[f].std() + 1e-9))
        if n == "elo+all": print("coefs", dict(zip(f, np.round(m.coef_[0], 3))))
    ll = log_loss(te.y, p, labels=[0, 1, 2]); base = ll if n == "elo" else base; print(f"{n:16s} log loss {ll:.4f}" + (f"  vs elo {ll - base:+.4f}" if base and n != "elo" else ""))
