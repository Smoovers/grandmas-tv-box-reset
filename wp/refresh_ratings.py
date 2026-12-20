"""Refresh the soccer team ratings (wp/soccer_model.json, stale since May 2026) by replaying every 2026-27 result from football-data.co.uk
(data/fd_full.csv.gz, through Dec 16 2026) on top of the existing ratings. Same Elo update as the original model (K=20*(1+0.6 ln(1+|gd|)), home adv 60)."""
import json, math, re, unicodedata, difflib, sys
import pandas as pd
M = json.load(open("wp/soccer_model.json")); elo = dict(M["elo"]); H = M["H"]; old = dict(elo)
SLUG = {"E0": "en.1", "SP1": "es.1", "D1": "de.1", "I1": "it.1", "F1": "fr.1", "N1": "nl.1", "P1": "pt.1", "T1": "tr.1", "SC0": "sco.1", "B1": "be.1", "G1": "gr.1"}
ALIAS = {"man city": "manchester city", "man united": "manchester united", "nott m forest": "nottingham forest", "ath madrid": "atletico madrid", "ath bilbao": "athletic club", "sociedad": "real sociedad",
         "betis": "real betis", "espanol": "espanyol", "vallecano": "rayo vallecano", "celta": "celta vigo", "alaves": "alaves", "m gladbach": "borussia monchengladbach", "leverkusen": "bayer leverkusen",
         "ein frankfurt": "eintracht frankfurt", "fc koln": "koln", "koln": "koln", "paris sg": "paris saint germain", "st etienne": "saint etienne", "inter": "inter milan", "milan": "ac milan", "verona": "hellas verona",
         "dortmund": "borussia dortmund", "bayern munich": "bayern munchen", "wolves": "wolverhampton wanderers", "tottenham": "tottenham hotspur", "newcastle": "newcastle united", "west ham": "west ham united", "brighton": "brighton hove albion",
         "leeds": "leeds united", "west brom": "west bromwich albion", "sp lisbon": "sporting cp", "sporting": "sporting cp", "benfica": "benfica", "porto": "porto", "nijmegen": "nec nijmegen", "ado den haag": "den haag", "go ahead eagles": "go ahead eagles",
         "heerenveen": "heerenveen", "psv eindhoven": "psv", "ajax": "ajax", "feyenoord": "feyenoord", "fortuna sittard": "fortuna sittard", "besiktas": "besiktas", "galatasaray": "galatasaray", "fenerbahce": "fenerbahce", "rb leipzig": "leipzig", "roma": "as roma", "for sittard": "fortuna sittard", "erzurumspor": "erzurum", "ath bilbao": "athletic bilbao", "espanol": "espanyol", "st gilloise": "union saint gilloise", "lille": "lille", "lyon": "lyon", "marseille": "marseille", "nice": "nice", "rennes": "rennes", "brest": "brest", "genoa": "genoa", "lazio": "lazio", "inter": "inter", "coventry": "coventry", "hull": "hull"}
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower(); s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(w for w in s.split() if w not in {"fc", "cf", "afc", "ac", "sc", "fk", "sv", "vfl", "vfb", "tsg", "fsv", "1", "cd", "ud", "rcd", "club", "calcio", "us", "sd", "rc"}) or s.strip()
keys = {}; 
for k in elo: sl, n = k.split("|", 1); keys.setdefault(sl, {})[norm(n)] = k
def key_for(sl, name, create):
    t = keys.get(sl, {}); n0 = norm(name)
    for n in (n0, ALIAS.get(n0, n0)):                                    # exact (before alias), then alias
        if n in t: return t[n], 1.0
    toks = set(ALIAS.get(n0, n0).split()); cand = [k for k in t if toks <= set(k.split()) or set(k.split()) <= toks]   # token subset either way, only if unique
    if len(cand) == 1: return t[cand[0]], 0.9
    m = difflib.get_close_matches(ALIAS.get(n0, n0), list(t), n=1, cutoff=0.85)
    if m: return t[m[0]], 0.8
    if create: k = f"{sl}|{name}"; elo[k] = 1450.0; t[n0] = k; keys.setdefault(sl, t); return k, 0.0
    return None, 0.0
D = pd.read_csv("data/fd_full.csv.gz", low_memory=False, usecols=lambda c: c in ("Div", "\u00ef\u00bb\u00bfDiv", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG")); D["Div"] = D["Div"].fillna(D.get("\u00ef\u00bb\u00bfDiv")); D["Date"] = pd.to_datetime(D.Date, errors="coerce")
D = D[D.Div.isin(SLUG) & (D.Date > pd.Timestamp(M.get("refreshed_through", "2026-07-01")))].dropna(subset=["FTHG", "FTAG", "Date"]).sort_values("Date"); print("matches to replay:", len(D), "latest", D.Date.max().date())
new, low, touched = set(), set(), set()
for r in D.itertuples():
    sl = SLUG[r.Div]; hk, hc = key_for(sl, r.HomeTeam, True); ak, ac = key_for(sl, r.AwayTeam, True)
    for k, c, n in ((hk, hc, r.HomeTeam), (ak, ac, r.AwayTeam)):
        if c == 0.0: new.add(k)
        elif c < 1.0: low.add(f"{n} -> {k}")
    gd = r.FTHG - r.FTAG; e = 1 / (1 + 10 ** (-(elo[hk] - elo[ak] + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    elo[hk] += k_ * (s - e); elo[ak] -= k_ * (s - e); touched.update((hk, ak))
# old model has duplicate names for some clubs (e.g. "Inter" and "FC Internazionale Milano"): copy the refreshed rating onto untouched near-duplicates
DUP = [("it.1|FC Internazionale Milano", "it.1|Inter"), ("es.1|Real Betis Balompié", "es.1|Real Betis"), ("nl.1|PSV", "nl.1|PSV Eindhoven"), ("nl.1|NEC", "nl.1|NEC Nijmegen"), ("nl.1|AZ", "nl.1|AZ Alkmaar"),
       ("nl.1|PEC Zwolle", "nl.1|FC Zwolle"), ("fr.1|Racing Club de Lens", "fr.1|RC Lens"), ("pt.1|Sport Lisboa e Benfica", "pt.1|Benfica"), ("gr.1|PAOK Saloniki", "gr.1|PAOK"), ("gr.1|Aris Saloniki", "gr.1|Aris"),
       ("gr.1|AEK Athen", "gr.1|AEK"), ("it.1|Parma AC", "it.1|Parma FC"), ("be.1|Waasland-Beveren", "be.1|Beveren")]
synced = []
for a_, b_ in DUP:                       # copy the refreshed rating (whichever of the pair was touched) onto its duplicate
    src, dst = (a_, b_) if a_ in touched else (b_, a_) if b_ in touched else (None, None)
    if src and src in elo and dst in elo: elo[dst] = elo[src]; synced.append(f"{dst} <- {src}")
print("synced duplicates:", synced[:40])
print("fuzzy matches (check):", sorted(low)[:60]); print("new/unmatched teams created at 1450:", sorted(new))
ch = sorted(((elo[k] - old[k], k) for k in old if k in elo and abs(elo[k] - old[k]) > 0.01), key=lambda x: -abs(x[0])); print("largest rating moves:", [(round(d), k) for d, k in ch[:12]])
M["elo"] = {k: round(v, 1) for k, v in elo.items()}; M["refreshed_through"] = str(D.Date.max().date()); json.dump(M, open("wp/soccer_model.json", "w"))
print("written; teams", len(elo))
