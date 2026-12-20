"""Independent soccer model from ESPN match detail. NO odds used anywhere (not as features, not as a target).
Features per team BEFORE each match: Elo, goals + shot-on-target + total-shot rates (attack/defence, EWMA, home/away split), possession/pass control,
late-goal / early-goal rates (when they score and concede), usual-XI absences (who is missing vs the team's regular starters, weighted by their recent output),
lineup continuity, formation family, rest days, fixture congestion.
Out-of-time test: train on the earliest part, test on the latest. Compared with Elo-only on the SAME matches."""
import glob, gzip, json, math, os, re, sys
from collections import defaultdict, deque
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

def fl(x, d=np.nan):
    try: return float(x)
    except (TypeError, ValueError): return d

def load():
    rows = []
    for f in sorted(glob.glob("data/espn/*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            tm = {t["ha"]: t for t in r["teams"] if t.get("ha")}
            if "home" not in tm or "away" not in tm or tm["home"].get("score") in (None, "") or tm["away"].get("score") in (None, ""): continue
            st = {s["id"]: s["s"] for s in r["stats"]}; ro = {x["ha"]: x for x in r["rosters"]}
            m = dict(date=pd.Timestamp(r["date"]).tz_localize(None) if pd.Timestamp(r["date"]).tzinfo is None else pd.Timestamp(r["date"]).tz_convert(None), slug=r["slug"], id=r["id"],
                     h=tm["home"]["id"], a=tm["away"]["id"], hn=tm["home"]["name"], an=tm["away"]["name"], hg=int(float(tm["home"]["score"])), ag=int(float(tm["away"]["score"])))
            for ha, tid in (("h", m["h"]), ("a", m["a"])):
                s = st.get(tid, {}); m[ha + "_sh"] = fl(s.get("totalShots")); m[ha + "_sot"] = fl(s.get("shotsOnTarget")); m[ha + "_pos"] = fl(s.get("possessionPct")); m[ha + "_pass"] = fl(s.get("passPct"))
                m[ha + "_cor"] = fl(s.get("wonCorners")); m[ha + "_yc"] = fl(s.get("yellowCards")); m[ha + "_rc"] = fl(s.get("redCards"))
                rr = ro.get("home" if ha == "h" else "away") or {}
                m[ha + "_form"] = rr.get("formation"); pl = rr.get("players", [])
                m[ha + "_xi"] = [p["id"] for p in pl if p.get("st") and p.get("id")]
                m[ha + "_out"] = {p["id"]: (fl((p.get("stats") or {}).get("totalGoals"), 0) * 3 + fl((p.get("stats") or {}).get("goalAssists"), 0) * 2 + fl((p.get("stats") or {}).get("shotsOnTarget"), 0)) for p in pl if p.get("id")}
            gh, ga = [], []
            for e in r.get("events", []):
                if e.get("goal") and e.get("clk"):
                    mm = re.findall(r"\d+", e["clk"]); mi = int(mm[0]) + (int(mm[1]) if len(mm) > 1 else 0) if mm else None
                    (gh if e.get("team") == m["h"] else ga).append(mi)
            m["h_goal_min"], m["a_goal_min"] = gh, ga; rows.append(m)
    d = pd.DataFrame(rows).sort_values("date").reset_index(drop=True); return d

def fam(f):
    try: p = [int(x) for x in str(f).split("-")]
    except ValueError: return (np.nan, np.nan)
    return (p[0], p[-1]) if p else (np.nan, np.nan)           # defenders, forwards

def build(d):
    elo = defaultdict(lambda: 1500.0); EW = 0.15; last = {}; recent_dates = defaultdict(lambda: deque(maxlen=8))
    ew = defaultdict(lambda: defaultdict(lambda: np.nan)); xi_hist = defaultdict(lambda: deque(maxlen=6)); out_hist = defaultdict(lambda: defaultdict(lambda: deque(maxlen=6)))
    ghome = defaultdict(lambda: deque(maxlen=8)); gaway = defaultdict(lambda: deque(maxlen=8)); late = defaultdict(lambda: deque(maxlen=10)); early = defaultdict(lambda: deque(maxlen=10)); lateA = defaultdict(lambda: deque(maxlen=10))
    rows = []
    def upd(t, key, v):
        if v != v: return
        o = ew[t][key]; ew[t][key] = v if o != o else o + EW * (v - o)
    for r in d.itertuples():
        f = {}
        for ha, t, o in (("h", r.h, r.a), ("a", r.a, r.h)):
            f[ha + "_elo"] = elo[t]
            for k in ("gf", "ga", "sotf", "sota", "shf", "sha", "pos", "pass"): f[f"{ha}_{k}"] = ew[t][k]
            q = list(xi_hist[t]); regs = [p for p, c in pd.Series([x for xi in q for x in xi]).value_counts().items() if c >= max(len(q) // 2, 1)] if len(q) >= 3 else []
            xi_now = set(getattr(r, ha + "_xi")); miss = [p for p in regs if p not in xi_now]
            f[ha + "_missn"] = len(miss) if regs else np.nan
            f[ha + "_missout"] = sum(np.mean(out_hist[t][p]) if out_hist[t][p] else 0 for p in miss) if regs else np.nan
            f[ha + "_cont"] = len(xi_now & set(q[-1])) / 11 if q and xi_now else np.nan
            f[ha + "_rest"] = min((r.date - last[t]).days, 14) if t in last else 7
            f[ha + "_cong"] = sum(1 for x in recent_dates[t] if (r.date - x).days <= 14)
            dfn, fwd = fam(getattr(r, ha + "_form")); f[ha + "_def"] = dfn; f[ha + "_fwd"] = fwd
            f[ha + "_late"] = np.mean(late[t]) if late[t] else np.nan; f[ha + "_early"] = np.mean(early[t]) if early[t] else np.nan; f[ha + "_lateA"] = np.mean(lateA[t]) if lateA[t] else np.nan
        f["h_homegf"] = np.mean(ghome[r.h]) if ghome[r.h] else np.nan; f["a_awaygf"] = np.mean(gaway[r.a]) if gaway[r.a] else np.nan
        f["elo_diff"] = f["h_elo"] - f["a_elo"]; rows.append(f)
        gd = r.hg - r.ag; e1 = 1 / (1 + 10 ** (-(elo[r.h] - elo[r.a] + 60) / 400)); act = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        kf = 22 * (1 + math.log(1 + abs(gd)) * 0.6); elo[r.h] += kf * (act - e1); elo[r.a] -= kf * (act - e1)
        for ha, t, gf, ga_ in (("h", r.h, r.hg, r.ag), ("a", r.a, r.ag, r.hg)):
            o = "a" if ha == "h" else "h"
            upd(t, "gf", gf); upd(t, "ga", ga_); upd(t, "sotf", getattr(r, ha + "_sot")); upd(t, "sota", getattr(r, o + "_sot")); upd(t, "shf", getattr(r, ha + "_sh")); upd(t, "sha", getattr(r, o + "_sh"))
            upd(t, "pos", getattr(r, ha + "_pos")); upd(t, "pass", getattr(r, ha + "_pass"))
            xi = getattr(r, ha + "_xi"); xi_hist[t].append(xi)
            for p, v in getattr(r, ha + "_out").items(): out_hist[t][p].append(v)
            mine = getattr(r, ha + "_goal_min"); theirs = getattr(r, o + "_goal_min")
            late[t].append(sum(1 for x in mine if x and x >= 60)); early[t].append(sum(1 for x in mine if x and x <= 30)); lateA[t].append(sum(1 for x in theirs if x and x >= 60))
            last[t] = r.date; recent_dates[t].append(r.date)
        ghome[r.h].append(r.hg); gaway[r.a].append(r.ag)
    F = pd.DataFrame(rows)
    for k in ("gf", "ga", "sotf", "sota", "shf", "sha", "pos", "pass", "late", "early", "lateA", "missn", "missout", "cont", "rest", "cong", "def", "fwd"): F["d_" + k] = F["h_" + k] - F["a_" + k]
    F["sum_gf"] = F.h_gf + F.a_gf; F["h_att_vs_def"] = F.h_sotf - F.a_sota; F["a_att_vs_def"] = F.a_sotf - F.h_sota
    return pd.concat([d.reset_index(drop=True), F], axis=1)

def main():
    d = load(); print("matches:", len(d), "span", d.date.min().date(), d.date.max().date(), "leagues", d.slug.nunique())
    D = build(d); y = np.where(D.hg > D.ag, 0, np.where(D.hg == D.ag, 1, 2))
    n = len(D); burn = D.groupby("slug").cumcount().values >= 8; cut = int(n * 0.72); tr = burn & (np.arange(n) < cut); te = burn & (np.arange(n) >= cut)
    print("train", tr.sum(), "test", te.sum(), "test starts", D.date[te].min().date())
    sets = {"Elo only": ["elo_diff"],
            "+ goals & shots (attack/defence)": ["elo_diff", "d_gf", "d_ga", "d_sotf", "d_sota", "d_shf", "d_sha", "h_att_vs_def", "a_att_vs_def"],
            "+ possession/passing": ["elo_diff", "d_gf", "d_ga", "d_sotf", "d_sota", "d_shf", "d_sha", "h_att_vs_def", "a_att_vs_def", "d_pos", "d_pass"],
            "+ lineup absences/continuity": ["elo_diff", "d_gf", "d_ga", "d_sotf", "d_sota", "d_shf", "d_sha", "h_att_vs_def", "a_att_vs_def", "d_pos", "d_pass", "d_missn", "d_missout", "d_cont", "h_missout", "a_missout"],
            "+ formation, rest, congestion, goal timing": None}
    base = sets["+ lineup absences/continuity"] + ["d_rest", "d_cong", "h_def", "a_def", "h_fwd", "a_fwd", "d_late", "d_early", "d_lateA", "h_homegf", "a_awaygf", "sum_gf"]; sets["+ formation, rest, congestion, goal timing"] = base
    base_ll = None
    for name, cols in sets.items():
        X = D[cols].astype(float); med = X[tr].median(); X = X.fillna(med)
        lr = LogisticRegression(C=0.5, max_iter=2000).fit((X[tr] - med) / (X[tr].std() + 1e-9), y[tr]); P = lr.predict_proba((X[te] - med) / (X[tr].std() + 1e-9)); ll = log_loss(y[te], P)
        hg = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=5.0).fit(X[tr], y[tr]); llg = log_loss(y[te], hg.predict_proba(X[te]))
        if base_ll is None: base_ll = ll
        print(f"{name:42s} logistic {ll:.4f} ({ll-base_ll:+.4f})  boosted {llg:.4f}")
    print("always base rates", round(log_loss(y[te], np.tile(np.bincount(y[tr]) / tr.sum(), (te.sum(), 1))), 4))
    D.to_pickle("/tmp/espn_features.pkl") if os.access("/tmp", os.W_OK) else None

if __name__ == "__main__": main()
