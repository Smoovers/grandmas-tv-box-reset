"""PHI offense tonight WITH Tanner McKee: game script + usage from his real starts, then price Kalshi's PHI passing/receiving ladders.
Assumptions (all marked): (1) McKee attempts/yards come from his 5 starts (2024 w18, 2025 w18, 2026 w6-8: att 41,40,45,35,34), scaled x.95 because tonight's total (35.5) is lower than theirs (~41);
(2) targets/attempt .96 (his 2026 starts: 44/45,...); (3) target shares = 2026 shares of players who actually had targets in weeks 13-15 and are not ruled out tonight (Barkley, Shipley, Cooper, Milton out), renormalised
(the out players' targets are spread pro-rata: INVENTED); (4) catch rate and yards/catch per player shrunk to league (20-target prior); (5) yards/catch ~ gamma(shape 2, mean ypr). Output -> data/nfl_phi_script.json"""
import json, glob, re, unicodedata, numpy as np, pandas as pd
nm = lambda s: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()).replace(" jr", "").replace(" iii", "").strip()
X = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob("/tmp/props/stats_player_week_202[4-6].csv"))]); X = X[(X.season_type == "REG") & (X.team == "PHI")]
S = X[X.season == 2026]; OUTN = {"saquon barkley", "will shipley", "darius cooper", "joe milton"}
S = S.assign(k=S.player_display_name.map(nm)); wk_tg = S.groupby("week").targets.sum()
_pres = lambda k: set(S[S.k == k].week)
WF = sorted(_pres("devonta smith") & _pres("makai lemon") & _pres("dallas goedert")); print("weeks with Smith, Lemon, Goedert all in:", WF)
def share(k):
    d = S[(S.k == k) & S.week.isin(WF)]; return d.targets.sum() / max(wk_tg[WF].sum(), 1)
last = S[S.week >= 12]; roster = set(last.k[(last.targets > 0) | (last.carries > 0)]) | {"dallas goedert"}
act = sorted(k for k in roster if k not in OUTN and S[(S.k == k)].position.iloc[0] != "QB")
Oshare = sum(share(k) for k in OUTN if k in set(S.k)); LGc, LGy, pr = 0.66, 11.5, 20.0
info = {}
for k in act:
    d = S[S.k == k]; tg, rc, yd = d.targets.sum(), d.receptions.sum(), d.receiving_yards.sum()
    info[k] = dict(name=d.player_display_name.iloc[0], share=share(k), cr=(rc + LGc * pr) / (tg + pr), ypr=(yd + LGy * pr * LGc) / (rc + pr * LGc))
print("out-players' target share:", round(Oshare, 3)); print(pd.DataFrame(info).T.sort_values("share", ascending=False).head(9).round(3).to_string())
st = [(41, 269), (40, 241), (45, 215), (35, 211), (34, 212)]; N = 20000; names = act
K = json.load(open("data/nfl_hou_phi.json")); allrows = []
for f in (0.0, 0.5, 1.0):
    rng = np.random.default_rng(1); tot = sum(v["share"] for v in info.values())
    sh = np.array([info[k]["share"] * (1 + f * Oshare / tot) for k in act]); sh = np.append(sh, max(0.0, 1 - sh.sum())); sh = sh / sh.sum()
    att = np.array([st[i][0] for i in rng.integers(0, 5, N)]) * (35.5 / 41.0) + rng.normal(0, 2.0, N); att = np.clip(np.round(att), 15, 55).astype(int)
    ypa = rng.normal(5.95, 0.9, N).clip(3.0, 9.5); pyd = att * ypa; comp = rng.binomial(att, np.clip(rng.normal(0.62, 0.05, N), 0.45, 0.8))
    tgt = np.round(att * 0.96).astype(int); tg_mat = np.array([rng.multinomial(t, sh) for t in tgt])[:, :-1]
    cr = np.array([info[k]["cr"] for k in act]); ypr = np.array([info[k]["ypr"] for k in act]); rc_mat = rng.binomial(tg_mat, cr[None, :]); yd_mat = np.zeros(rc_mat.shape)
    for j in range(len(act)):
        yd_mat[:, j] = np.array([rng.gamma(2.0 * k_, ypr[j] / 2.0) if k_ > 0 else 0.0 for k_ in rc_mat[:, j]])
    for ser, stat in (("KXNFLPASSYDS", "pass_yds"), ("KXNFLPASSATT", "pass_att"), ("KXNFLPASSCOMP", "pass_comp"), ("KXNFLREC", "rec"), ("KXNFLRECYDS", "rec_yds")):
        for r in K.get(ser, []):
            m = re.match(r"(.+?): (\d+)\+", r["yes_sub_title"] or "")
            if not m or r.get("yes_ask_dollars") is None: continue
            who, thr = nm(m.group(1)), int(m.group(2)); ya, yb = float(r["yes_ask_dollars"]), float(r["yes_bid_dollars"])
            if who == "tanner mckee": sim = {"pass_yds": pyd, "pass_att": att, "pass_comp": comp}.get(stat); label = "Tanner McKee"
            elif who in act and stat in ("rec", "rec_yds"): j = act.index(who); sim = rc_mat[:, j] if stat == "rec" else yd_mat[:, j]; label = info[who]["name"]
            else: continue
            if sim is None: continue
            allrows.append(dict(player=label, stat=stat, line=thr, f=f, p_sim=float((sim >= thr).mean()), kalshi=(ya + yb) / 2, yes_ask=ya, yes_bid=yb, ticker=r["ticker"], mean=float(sim.mean())))
D = pd.DataFrame(allrows); D.to_json("data/nfl_phi_script.json", orient="records")
print("sum of active shares:", round(sum(v["share"] for v in info.values()),3)); print("McKee mean att/yds (f=1):", round(att.mean(), 1), round(pyd.mean()))
W = D.pivot_table(index=["player", "stat", "line", "kalshi", "yes_ask", "yes_bid"], columns="f", values="p_sim").reset_index(); W.columns = ["player", "stat", "line", "kalshi", "yes_ask", "yes_bid", "f0", "f50", "f100"]
W["lo"] = W[["f0", "f50", "f100"]].min(axis=1); W["hi"] = W[["f0", "f50", "f100"]].max(axis=1)
W["robust"] = np.where(W.lo - W.kalshi >= 0.08, "YES", np.where(W.kalshi - W.hi >= 0.08, "NO", ""))
W["gap50"] = W.f50 - W.kalshi
print(W[W.robust != ""].groupby(["player", "stat"]).agg(n=("line", "size"), lines=("line", lambda x: f"{x.min()}-{x.max()}"), kalshi_mid=("kalshi", "median"), sim_mid=("f50", "median"), side=("robust", "first")).round(2).to_string())
print("\nrows", len(W), "robust", int((W.robust != "").sum()))
