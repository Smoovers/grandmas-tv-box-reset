"""Soccer forward test (PAPER ONLY, read-only). The honest test of the soccer edge.

Every POLL seconds: read live soccer from ESPN (score + minute), price all six sides with the Elo-Poisson
model (Home/Away/Draw YES and NO), and compare with Kalshi's REAL bid/ask (not last trade + 1c).
Opens a paper position only when edge after fee >= MIN_EDGE for PERSIST polls. Exits only to cut losses.
Every sample (real bid/ask + fair) is logged so we can check later whether the edge was real.
It never places a real order. Each pick is labelled pregame or live.
"""
import os, sys, re, json, math, time, difflib, unicodedata
from datetime import datetime, timezone, timedelta
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import scanner as S
import numpy as np
from scipy.stats import poisson

B = "https://site.api.espn.com/apis/site/v2/sports"
SL = {"eng.1": "en.1", "esp.1": "es.1", "ger.1": "de.1", "ita.1": "it.1", "fra.1": "fr.1", "ned.1": "nl.1",
      "por.1": "pt.1", "tur.1": "tr.1", "sco.1": "sco.1", "bel.1": "be.1", "gre.1": "gr.1", "ksa.1": "sa.1"}
BANK = float(os.environ.get("BANK", "47")); STAKE_FRAC = float(os.environ.get("STAKE_FRAC", "0.05"))
MIN_EDGE = float(os.environ.get("MIN_EDGE", "0.12")); PERSIST = int(os.environ.get("PERSIST", "2"))
MIN_ASK, MAX_ASK, MAX_VALUE_ASK = 0.10, 0.93, 0.90; MAX_SPREAD = 0.06; EXIT_HYST = 0.02; POLL = 60
MAX_DISAGREE = float(os.environ.get("MAX_DISAGREE", "0.30"))   # model vs market this far apart = probably model/data bug
PRE_HOURS = float(os.environ.get("PRE_HOURS", "6"))            # watch pregame this long before kickoff
SHRINK_W = float(os.environ.get("SHRINK_W", "0.5"))          # anchor to market: L = L_mkt + w*(L_model - L_mkt)
PRE_ENTRY_MIN = float(os.environ.get("PRE_ENTRY_MIN", "75"))  # pregame picks only after lineups are out (~1h before kickoff)
STATE_F = os.path.join(ROOT, "soccer_state.json"); LOG_F = os.path.join(ROOT, "soccer_log.jsonl")
STOP = {"fc", "cf", "afc", "ac", "as", "ssc", "sc", "fk", "sv", "vfl", "vfb", "tsg", "fsv", "1", "cd", "ud", "rcd", "real", "club", "de",
        "calcio", "ss", "us", "sd", "rc", "og", "aj", "if", "bk", "sk", "kv", "krc", "kaa", "ksc", "rsc"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower(); s = re.sub(r"[^a-z0-9 ]", " ", s)
    t = [w for w in s.split() if w not in STOP]; return " ".join(t) if t else s.strip()


def get(u):
    for i in range(3):
        try: return S.get_json(u)
        except Exception as e:
            if i == 2: print("  fail", u[-60:], str(e)[:60]); return None
            time.sleep(1 + i)


import knowledge as K
GS_G = 0.10
_LS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "league_shift.json")))
LSHIFT = {"sco.1": _LS["SC0"], "gr.1": _LS["G1"], "nl.1": _LS["N1"], "tr.1": _LS["T1"], "pt.1": _LS["P1"], "en.1": _LS["E0"], "es.1": _LS["SP1"], "it.1": _LS["I1"], "de.1": _LS["D1"], "fr.1": _LS["F1"], "be.1": _LS["B1"]}
DC_RHO = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dc_model.json")))["rho"]
M = json.load(open(os.path.join(HERE, "soccer_model.json")))
a1, a2, c, H, F, elo = M["a1"], M["a2"], M["c"], M["H"], M["F"], M["elo"]
TEAMS = {}
for k in elo:
    lg, n = k.split("|", 1); TEAMS.setdefault(lg, {})[norm(n)] = k


def rating(lg, name):
    t = TEAMS.get(lg, {}); m = difflib.get_close_matches(norm(name), list(t), n=1, cutoff=0.6)
    return elo[t[m[0]]] if m else None


# ---- live state from Livescore (NOT ESPN): score, minute, red cards, xG, shots, passes ----
import urllib.request
LS_B = "https://prod-public-api.livescore.com/v1/api/app"
LS_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept": "application/json"}
LS_LIVE = []; LS_STATS = {}
def ls_get(path):
    for i in range(2):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(f"{LS_B}/{path}?locale=en", headers=LS_UA), timeout=20).read())
        except Exception as ex:
            if i == 1: print("  livescore fail", path[:40], str(ex)[:50])
            time.sleep(1)
def ls_refresh():
    global LS_LIVE, LS_STATS
    LS_STATS = {}; d = ls_get("live/soccer/0") or {}
    LS_LIVE = [dict(ev, _stage=" ".join(str(st.get(k) or "") for k in ("Cnm", "CompN", "Snm"))) for st in d.get("Stages", []) for ev in st.get("Events", [])]
def _nm(x): return norm(x)
_YOUTH = re.compile(r"\b(u ?1[5-9]|u ?2[0-3]|women|womens|woman|w|b|ii|reserves?|youth|juniors?|feminin\w*)\b", re.I)
def ls_kick_ok(ev, kick):
    """Same game only: kickoff time within 45 min of the scheduled kickoff (guards against reserve/youth/women's matches with near-identical club names)."""
    if kick is None: return True
    try: k = datetime.strptime(str(ev.get("Esd"))[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except Exception: return True
    return abs((k - kick).total_seconds()) <= 45 * 60
def ls_find(hn, an, kick=None):
    best, bs = None, 0.0
    for ev in LS_LIVE:
        try: a, b = _nm(ev["T1"][0]["Nm"]), _nm(ev["T2"][0]["Nm"])
        except Exception: continue
        if not ls_kick_ok(ev, kick): continue
        if _YOUTH.search(" ".join((ev["T1"][0]["Nm"], ev["T2"][0]["Nm"], ev.get("_stage", "")))) and not _YOUTH.search(hn + " " + an): continue
        sc = min(difflib.SequenceMatcher(None, _nm(hn), a).ratio(), difflib.SequenceMatcher(None, _nm(an), b).ratio())
        if sc > bs: best, bs = ev, sc
    return best if bs >= 0.72 else None
def ls_minute(eps):
    t = str(eps or "").strip()
    if t.upper() in ("HT", "HALF TIME"): return 45
    if t.upper() in ("FT", "AET", "AP", "NS", "POSTP", "CANC", "ABD"): return None
    mm = re.findall(r"\d+", t)
    if not mm: return None
    if int(mm[0]) == 45 and len(mm) > 1: return 45                     # 1st-half stoppage: still minute 45, not 2nd-half minute 47
    return int(mm[0]) + (int(mm[1]) if len(mm) > 1 else 0)
def ls_state(hn, an, kick=None):
    ev = ls_find(hn, an, kick)
    if not ev: return None
    mi = ls_minute(ev.get("Eps"))
    if mi is None: return None
    try: hs_, as__ = int(ev.get("Tr1") or 0), int(ev.get("Tr2") or 0)
    except Exception: return None
    eid = ev["Eid"]; st = LS_STATS.get(eid)
    if st is None: st = LS_STATS[eid] = ls_get(f"statistics/soccer/{eid}") or {}
    S_ = {x.get("Tnb"): x for x in st.get("Stat", [])}; s1, s2 = S_.get(1, {}), S_.get(2, {})
    out = dict(hs=hs_, **{"as": as__}, minute=mi, eid=eid, rh=max(s1.get("Rcs", 0) or 0, s1.get("YRcs", 0) or 0), ra=max(s2.get("Rcs", 0) or 0, s2.get("YRcs", 0) or 0), ctrl=None)
    if s1 and s2:
        shots = lambda x: (x.get("Shon", 0) or 0) + (x.get("Shof", 0) or 0) + (x.get("Shbl", 0) or 0)
        share = lambda a, b: a / (a + b) if a + b > 0 else 0.5
        out["ctrl"] = dict(xg=[s1.get("Xg"), s2.get("Xg")], shots=[shots(s1), shots(s2)], sot=[s1.get("Shon", 0), s2.get("Shon", 0)], pss=[s1.get("Pss", 0), s2.get("Pss", 0)], cor=[s1.get("Cos", 0), s2.get("Cos", 0)],
                           shot_share=round(share(shots(s1), shots(s2)), 3), sot_share=round(share(s1.get("Shon", 0) or 0, s2.get("Shon", 0) or 0), 3), pass_share=round(share(s1.get("Pss", 0) or 0, s2.get("Pss", 0) or 0), 3))
    return out
def controller(ctrl, minute):
    """Jacob's read: a side that is dominating on xG, shots, shots on target and the ball (30'-70') and isn't losing 'won't lose'. returns 'H'/'A'/None. UNVALIDATED: no historical live-stat data exists yet, so this is only logged + paper-traded."""
    if not ctrl or not (30 <= minute <= 70) or None in ctrl["xg"]: return None
    dx = ctrl["xg"][0] - ctrl["xg"][1]
    if dx >= 0.25 and ctrl["shot_share"] >= 0.55 and ctrl["sot_share"] >= 0.5 and ctrl["pass_share"] >= 0.5: return "H"
    if -dx >= 0.25 and ctrl["shot_share"] <= 0.45 and ctrl["sot_share"] <= 0.5 and ctrl["pass_share"] <= 0.5: return "A"
    return None


HIST = K.load_hist(); _LU = {}
def lineups(slug, eid, htid, atid, poll):
    """starting XIs from ESPN's summary once published (~1h before kickoff); compares with each team's usual XI from ESPN history."""
    ck = (slug, eid); c = _LU.get(ck)
    if c and (c["res"] or poll - c["poll"] < 5): return c["res"]
    res = None; su = get(f"{B}/soccer/{slug}/summary?event={eid}")
    try:
        by = {}
        for r in (su or {}).get("rosters", []):
            xi = {str((p.get("athlete") or {}).get("id")) for p in r.get("roster", []) if p.get("starter")}
            by[str(r.get("team", {}).get("id"))] = (xi, r.get("formation"))
        if htid in by and atid in by and len(by[htid][0]) == 11 and len(by[atid][0]) == 11:
            res = (K.lineup_info(HIST, htid, *by[htid]), K.lineup_info(HIST, atid, *by[atid]))
            if not (res[0] and res[1]): res = None
    except Exception as ex: print("  lineup parse fail", str(ex)[:60])
    _LU[ck] = dict(res=res, poll=poll); return res


def best_ob(ob, side):
    o = ob.get("orderbook_fp") or ob.get("orderbook") or {}; a = o.get(side) or o.get(side + "_dollars")
    try: return max(float(x[0]) for x in a) if a else None
    except Exception: return None


def probs(l1, l2, minute, g1, g2):
    f = K.rem_frac(max(int(minute), 0), F); k = np.arange(13)     # stoppage-aware clock: goals after 90' are ~7% of all goals (was clamped at 90 => f=0 => P=1.00 at 1-1 90')
    lead = g1 - g2; L1, L2 = l1 * f * math.exp(-GS_G * lead), l2 * f * math.exp(GS_G * lead)    # game state: leader eases off, trailer pushes (g=0.10; test log loss at 41' 0.8308 -> 0.8256)
    M2 = np.outer(poisson.pmf(k, L1), poisson.pmf(k, L2)); d = (g1 - g2) + k[:, None] - k[None, :]
    for fi in (0, 1):                                    # Dixon-Coles: lift 0-0 / 1-1, trim 1-0 / 0-1, on the FINAL score (rho fitted on 36k games, out-of-time gain)
        for fj in (0, 1):
            i, j = fi - g1, fj - g2
            if i >= 0 and j >= 0: M2[i, j] *= max({(0, 0): 1 - L1 * L2 * DC_RHO, (0, 1): 1 + L1 * DC_RHO, (1, 0): 1 + L2 * DC_RHO, (1, 1): 1 - DC_RHO}[(fi, fj)], 1e-6)
    M2 = M2 / M2.sum()
    return float(M2[d > 0].sum()), float(M2[d == 0].sum()), float(M2[d < 0].sum())


def _lo(p): p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))


def anchored(fair, mid):
    """Bayesian-style log-odds update from the live market prior (market mid) toward the model."""
    return 1 / (1 + math.exp(-(_lo(mid) + SHRINK_W * (_lo(fair) - _lo(mid)))))


def minute_of(st):
    nm = (st["type"].get("name") or ""); per = st.get("period", 1)
    if "HALF" in nm and "FIRST" not in nm and "SECOND" not in nm: return 45
    txt = st.get("displayClock") or ""; mm = re.findall(r"\d+", txt)
    m = (int(mm[0]) + (int(mm[1]) if len(mm) > 1 else 0)) if mm else 0
    return min(m, 45) if per == 1 else max(min(m, 110), 45)


_ACTIVE = None


def kalshi_all():
    """First call scans every soccer series once; later calls only re-read series that have games in the next 3 days (avoids 429s)."""
    global _ACTIVE
    ser = list(S.SOCCER_OVERRIDES) if _ACTIVE is None else list(_ACTIVE)
    if _ACTIVE is None:
        try:
            ks = S.get_json(S.KALSHI + "/series?" + S.urllib.parse.urlencode({"category": "Sports", "tags": "Soccer"}))
            ser += [x["ticker"] for x in ks.get("series", []) if x["ticker"].endswith("GAME") and x["ticker"] not in ser]
            print("  ALL KALSHI SOCCER SERIES:", [(x["ticker"], x.get("title", "")[:30]) for x in ks.get("series", [])])
        except Exception as e: print("series list failed:", e)
    ev = {}; act = []; today = datetime.now(timezone.utc).date()
    for s_ in ser:
        for k in range(3):
            try:
                time.sleep(0.25); g = S.group_events(S.kalshi_markets(s_)); break
            except Exception as e:
                g = None; time.sleep(2 + 2 * k)
        if g is None: act.append(s_) if _ACTIVE is not None else None; print("  kalshi", s_, "failed"); continue
        ev.update(g)
        if any(abs((e["date"] - today).days) <= 3 for e in g.values()): act.append(s_)
    _ACTIVE = act; return ev


def sides(mk, home, away, ph, pd_, pa):
    """six sides -> (label, fair, ask, bid, ticker). NO ask = 1 - yes_bid, NO bid = 1 - yes_ask (real book)."""
    out = []
    for label, key, p, code in ((home, home, ph, "H"), (away, away, pa, "A"), ("Draw", "Draw", pd_, "D")):
        m = mk.get(key)
        if not m: continue
        ya, yb = S.price(m, "yes_ask"), S.price(m, "yes_bid")
        na, nb = S.price(m, "no_ask"), S.price(m, "no_bid")
        if na is None and yb is not None: na = 1 - yb
        if nb is None and ya is not None: nb = 1 - ya
        out.append((f"{label} YES", p, ya, yb, m["ticker"], "yes", code))
        out.append((f"NO {label}", 1 - p, na, nb, m["ticker"], "no", code))
    return out


def load():
    if os.path.exists(STATE_F): return json.load(open(STATE_F))
    return {"open": {}, "closed": [], "seen": {}, "bank": BANK, "samples": 0}


def settle(state, gid, hs, as_):
    res = "H" if hs > as_ else "A" if as_ > hs else "D"
    for w in list(state.get("cut_watch", [])):                  # counterfactual: what would HOLDING have done?
        if w["game"] != gid: continue
        yes_won = w["settles_on"] == res; win = yes_won if w["kind"] == "yes" else not yes_won
        hold = ((1.0 - w["ask"] - w["fee"]) if win else -(w["ask"] + w["fee"])) * w["n"]
        for c_ in state["closed"]:
            if c_["ticker"] == w["ticker"] and c_.get("exit", "").startswith("sold") and "hold_pnl" not in c_: c_["hold_pnl"] = round(hold, 2); c_["hold_result"] = "WIN" if win else "LOSS"
        state["cut_watch"].remove(w); print(f"  COUNTERFACTUAL {w['label']}: held would be {hold:+.2f}")
    for tk, p in list(state["open"].items()):
        if p["game"] != gid: continue
        yes_won = p["settles_on"] == res
        win = yes_won if p["kind"] == "yes" else not yes_won
        pnl = (1.0 - p["ask"] - p["fee"]) * p["n"] if win else -(p["ask"] + p["fee"]) * p["n"]
        p.update(result="WIN" if win else "LOSS", pnl=round(pnl, 2), exit="settle", final=f"{hs}-{as_}")
        state["closed"].append(p); del state["open"][tk]; state["bank"] = round(state["bank"] + pnl, 2)
        print(f"  SETTLED {p['label']} {p['result']} {pnl:+.2f}")


def run(minutes):
    state = load(); end = time.time() + minutes * 60; poll = 0; kev = {}; last_k = 0
    while True:
        poll += 1; now = datetime.now(timezone.utc); t0 = time.time()
        if t0 - last_k > 60 or not kev: kev = kalshi_all(); last_k = t0
        nlive = npre = 0; ls_refresh()
        for slug, lg in SL.items():
            sb = get(f"{B}/soccer/{slug}/scoreboard")
            for e in (sb or {}).get("events", []):
                comp = e["competitions"][0]; cs = {x["homeAway"]: x for x in comp["competitors"]}
                hn, an = cs["home"]["team"]["displayName"], cs["away"]["team"]["displayName"]
                stt = e["status"]["type"].get("state"); gid = f"{slug}:{e['id']}"
                hs, as_ = int(cs["home"].get("score") or 0), int(cs["away"].get("score") or 0)
                if stt == "post":
                    if any(p["game"] == gid for p in list(state["open"].values()) + state.get("cut_watch", [])): settle(state, gid, hs, as_)
                    continue
                kick = S.parse_time(e["date"])
                if stt == "pre" and not (timedelta(0) < kick - now <= timedelta(hours=PRE_HOURS)): continue
                rh, ra = rating(lg, hn), rating(lg, an)
                if rh is None or ra is None: continue          # unknown team: no rating, no pick
                d = (rh + H - ra) / 400; l1, l2 = math.exp(a1 + c * d), math.exp(a2 - c * d)
                minute = 0 if stt == "pre" else minute_of(e["status"])
                lsx = ls_state(hn, an, kick) if stt == "in" else None
                if lsx: hs, as_, minute = lsx["hs"], lsx["as"], lsx["minute"]        # live state comes from Livescore, not ESPN
                ctl = controller(lsx["ctrl"], minute) if lsx else None
                reds = 0; rh_, ra_ = 0, 0
                htid, atid = str(cs["home"]["team"].get("id")), str(cs["away"]["team"].get("id"))
                try:
                    for d_ in (e.get("competitions") or [{}])[0].get("details", []) or []:
                        if d_.get("redCard") is True or str((d_.get("type") or {}).get("text", "")).strip().lower() in ("red card", "second yellow card"):
                            if str((d_.get("team") or {}).get("id")) == htid: rh_ += 1
                            elif str((d_.get("team") or {}).get("id")) == atid: ra_ += 1
                except Exception: pass
                if lsx: rh_, ra_ = lsx["rh"], lsx["ra"]                                          # red cards from Livescore team stats
                lu = lineups(slug, e["id"], htid, atid, poll); lih, lia = (lu or (None, None))
                m1, m2 = K.red_mult(rh_, ra_); u1, u2 = K.lineup_mult(lih, lia); l1, l2 = l1 * m1 * u1, l2 * m2 * u2    # red cards + lineup knowledge change the scoring rates
                ph, pd_, pa = probs(l1, l2, minute, hs, as_)
                reds = 0                                        # red cards (incl. second yellows) change the game state; the model assumes 11 v 11, so no NEW entries once one appears
                try:
                    for d_ in (e.get("competitions") or [{}])[0].get("details", []) or []:
                        if d_.get("redCard") is True or str((d_.get("type") or {}).get("text", "")).strip().lower() in ("red card", "second yellow card"): reds += 1
                except Exception: pass
                reds = (rh_ + ra_) if lsx else max(reds, rh_ + ra_)
                mk = S.match_game({"commence_time": e["date"], "home_team": hn, "away_team": an, "probs": {"Draw": 1}}, kev)
                if not mk: continue
                phase = "pregame" if stt == "pre" else "live"; nlive += stt == "in"; npre += stt == "pre"
                rows = sides(mk, hn, an, ph, pd_, pa)
                yes_asks = [a_ for l_, _, a_, _, _, k_, _ in rows if k_ == "yes"]
                if len(yes_asks) == 3 and all(a_ is not None for a_ in yes_asks):      # multi-outcome check: buy all three YES
                    cost3 = sum(a_ + S.fee(a_) for a_ in yes_asks)
                    if cost3 < 1.0 and f"arb{gid}" not in state["seen"]:
                        state["seen"][f"arb{gid}"] = 1
                        print(f"  >>> ARB: all three YES cost {cost3:.3f} < 1.00 ({hn} v {an})")
                        S.create_issue(f"SOCCER ARB (paper): {hn} v {an} all 3 YES = {cost3:.3f}", f"Buying Home+Draw+Away YES costs {cost3:.3f} incl. fees and pays $1.00. Check depth before believing it. PAPER ONLY.")
                seen = state["seen"].setdefault(gid, {"streak": {}, "lastlog": 0})
                if poll == 1 and nlive + npre <= 2: print("  sample market keys:", sorted(k for k in list(mk.values())[0].keys() if "size" in k or "liq" in k or "bid" in k or "ask" in k))
                print(f"  {phase.upper()} {an} {as_}-{hs} {hn} {minute}' reds={rh_}/{ra_}: model H/D/A {ph:.0%}/{pd_:.0%}/{pa:.0%}" + (f" | LS xG {lsx['ctrl']['xg']} sh {lsx['ctrl']['shots']} sot {lsx['ctrl']['sot']} ctl={ctl}" if lsx and lsx.get('ctrl') else (" | LS none" if stt == "in" else "")) + (f" | lineup miss {lih['miss']}/{lia['miss']} chg {lih['chg']}/{lia['chg']} form {lih['form']}({'shift' if lih['fshift'] else 'same'})/{lia['form']}({'shift' if lia['fshift'] else 'same'})" if lih and lia else " | lineups not out"))
                if time.time() - seen["lastlog"] >= 60:
                    seen["lastlog"] = time.time(); state["samples"] += 1
                    with open(LOG_F, "a") as f:
                        f.write(json.dumps(dict(t=now.isoformat(timespec="seconds"), g=gid, ph=phase, min=minute, reds=reds, ls=(lsx or {}).get("ctrl"), ctl=ctl, src=("livescore" if lsx else "espn"), sc=f"{hs}-{as_}",
                            sides=[[l, round(p_, 4), a, b, (round(anchored(p_, (a + b) / 2), 4) if a is not None and b is not None else None)] for l, p_, a, b, _, _, _ in rows],
                            overround=(round(sum(yes_asks), 4) if len(yes_asks) == 3 and all(a_ is not None for a_ in yes_asks) else None),
                            depth={m_["ticker"][-6:]: {k_: v_ for k_, v_ in m_.items() if "size" in k_ or "liquidity" in k_ or k_ in ("volume_24h_fp", "open_interest_fp")} for m_ in mk.values()})) + "\n")
                held = [p for p in state["open"].values() if p["game"] == gid]
                for label, fair, ask, bid, tk, kind, code in rows:
                    if ask is None or bid is None: continue
                    mid = (ask + bid) / 2
                    if abs(fair - mid) > MAX_DISAGREE: seen["streak"][label] = 0; continue    # probable model bug, no trade
                    if tk in state["open"]:                                                    # manage: cut losses only
                        p = state["open"][tk]
                        if p["label"] != label: continue
                        net = bid - S.fee(bid)
                        changed = (f"{hs}-{as_}" != p.get("entry_score", f"{hs}-{as_}")) or (reds != p.get("entry_reds", reds))      # THESIS EXIT: only if the game state changed since entry
                        if not changed: p["cut_streak"] = 0; continue
                        if bid < p["ask"] and net >= fair - EXIT_HYST: p["cut_streak"] = p.get("cut_streak", 0) + 1
                        else: p["cut_streak"] = 0
                        if p["cut_streak"] >= 2:                                                                                 # and it must persist 2 polls
                            p["cut_reason"] = f"state changed: entered at {p.get('entry_score')} reds {p.get('entry_reds')}, now {hs}-{as_} reds {reds}"
                            pnl = (net - p["ask"] - p["fee"]) * p["n"]
                            p.update(result="CUT", pnl=round(pnl, 2), exit=f"sold @{bid:.2f} min {minute}", final=f"{hs}-{as_}")
                            state["closed"].append(p); state.setdefault("cut_watch", []).append(dict(p)); del state["open"][tk]; state["bank"] = round(state["bank"] + pnl, 2)
                            print(f"  >>> CUT LOSS {label} sold {bid:.2f} (paid {p['ask']:.2f}) {pnl:+.2f}")
                        continue
                    ok = reds <= 2 and MIN_ASK <= ask <= MAX_ASK and (ask - bid) <= MAX_SPREAD and not held and (stt == "in" or kick - now <= timedelta(minutes=PRE_ENTRY_MIN))
                    e_ = S.edge(fair, ask) if ok else -1
                    li_fav = None if code == "D" else ((lih if code == "H" else lia) if kind == "yes" else (lih if code == "H" else lia))
                    lineups_ok = (stt == "in") or (lih is not None and lia is not None)                 # pregame tier calls wait for the real lineups
                    tier = K.tier_of(kind, code, fair + LSHIFT.get(lg, 0.0) * (1.0 if kind == "yes" else 0.5), mid, reds, li_fav) if (ok and lineups_ok) else None   # league favourite-bias (Jacob's dominant-club leagues)
                    need = MIN_EDGE + (0.04 if reds else 0.0) + (0.04 if code == "D" else 0.0)       # draw sides: the market prices draws better than a goals model; need extra edge                                           # with a red card the model is less certain: ask for more
                    if tier is None and ok and ctl and kind == "no" and code == ("A" if ctl == "H" else "H") and reds == 0 and ((hs >= as_) if ctl == "H" else (as_ >= hs)) \
                       and ((rh + H - ra) if ctl == "H" else (ra - rh - H)) >= -60 and not (li_fav and (li_fav["chg"] >= 5 or li_fav["miss"] >= 3)): tier = "CONTROL"   # 'NO <the other team>' = the controlling side doesn't lose
                    qual = (e_ >= need and ask <= MAX_VALUE_ASK) or (tier is not None and e_ >= (0.0 if tier == "CONTROL" else 0.015))    # value pick, or a knowledge-tier call priced at/under fair
                    seen["streak"][label] = seen["streak"].get(label, 0) + 1 if qual else 0
                    if seen["streak"][label] >= PERSIST and not any(c_["ticker"] == tk and c_["label"] == label for c_ in state["closed"]):
                        try:                                                                    # REST quotes can be stale: re-price on the real orderbook before entering
                            ob = S.get_json(S.KALSHI + f"/markets/{tk}/orderbook"); oyb, onb = best_ob(ob, "yes"), best_ob(ob, "no")
                        except Exception: oyb = onb = None
                        if oyb is None or onb is None: continue
                        ask_o, bid_o = ((1 - onb), oyb) if kind == "yes" else ((1 - oyb), onb)
                        if S.edge(fair, ask_o) < ((0.0 if tier == "CONTROL" else 0.015) if tier else need) or ask_o > MAX_ASK or (not tier and ask_o > MAX_VALUE_ASK): seen["streak"][label] = 0; print(f"  skip {label}: orderbook ask {ask_o:.2f} vs REST {ask:.2f}"); continue
                        ask, bid = ask_o, bid_o
                        cost_ = ask + S.fee(ask); kf = min(0.25 * 0.6 * max(fair - cost_, 0.0) / (1 - cost_), STAKE_FRAC)    # quarter Kelly on a 0.6-haircut edge, capped at 5%
                        stake = kf * state["bank"]; n = max(int(stake // cost_), 1)
                        settles_on = code
                        pos = dict(ticker=tk, game=gid, label=label, kind=kind, ask=ask, bid_at_entry=bid, fair=round(fair, 4), n=n, fee=S.fee(ask),
                                   phase=phase, minute=minute, t=now.isoformat(timespec="seconds"), settles_on=settles_on,
                                   anchored_fair=round(anchored(fair, mid), 4), kick=e["date"], entry_score=f"{hs}-{as_}", entry_reds=reds, tier=tier or "VALUE", reds_entry=[rh_, ra_],
                                   lineup=(dict(home=lih, away=lia) if lih and lia else None),
                                   thesis=f"{tier or 'VALUE'} {phase} {label}: model {fair:.0%} vs ask {ask:.2f}, market mid {mid:.2f}; ratings through {M.get('refreshed_through','?')}; reds {rh_}/{ra_}")
                        state["open"][tk] = pos; held.append(pos)
                        body = (f"PAPER ONLY (no real order). {phase.upper()} pick. {an} {as_}-{hs} {hn}, minute {minute}.\n\n"
                                f"{label}: model {fair:.0%}, Kalshi real ask {ask:.2f} / bid {bid:.2f} (fee ~{S.fee(ask):.2f}). Edge {e_*100:.1f} pts held {PERSIST} polls. "
                                f"Paper size {n} contracts (~${n*(ask+S.fee(ask)):.2f}).\n\nTier: {tier or 'VALUE'}. Thesis stored at entry: {pos['thesis']}. Lineup: " + (f"home missing {lih['missing']} (changes {lih['chg']}, formation {lih['form']}); away missing {lia['missing']} (changes {lia['chg']}, formation {lia['form']})" if lih and lia else "not out yet") + f". Exit only if the game state changes against it.")
                        print(f"  >>> PAPER ENTRY ({phase}) {label} @ {ask:.2f} model {fair:.0%} edge {e_*100:.1f}")
                        S.create_issue(f"SOCCER PAPER [{tier or 'VALUE'}] ({phase}): {label} @ {ask:.2f} ({hn} v {an})", body)
        print(f"poll {poll}: live {nlive}, pre {npre}, open {len(state['open'])}, closed {len(state['closed'])}, paper bank ${state['bank']:.2f}")
        json.dump(state, open(STATE_F, "w"), indent=1, sort_keys=True)
        if time.time() + POLL >= end: break
        time.sleep(max(POLL - (time.time() - t0), 1))
    json.dump(state, open(STATE_F, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 5)
