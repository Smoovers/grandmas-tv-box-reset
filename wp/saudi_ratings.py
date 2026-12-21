"""Saudi Pro League ratings: seed from 2025-26 final table points-per-game, then replay every 2026-27 league result (data/saudi_raw.json). Same Elo update as the other leagues."""
import json, math, re, collections
T = """Al-Nassr 86|Al-Hilal 84|Al-Ahli 81|Al-Qadsiah 77|Al-Ittihad 55|Al-Taawoun 53|Al-Ettifaq 50|Neom 45|Al-Hazem 42|Al-Fayha 38|Al-Fateh 37|Al-Khaleej 37|Al-Shabab 35|Al-Kholood 33|Al-Riyadh 30|Damac 29|Al-Okhdood 20|Al-Najma 16"""
AL = {"neomsc": "neom", "alfeiha": "alfayha", "alhazm": "alhazem"}
norm = lambda s: (lambda k: AL.get(k, k))(re.sub(r"[^a-z0-9]", "", s.lower()))
seed = {norm(x.rsplit(" ", 1)[0]): int(x.rsplit(" ", 1)[1]) / 34 for x in T.split("|")}
M = json.load(open("wp/soccer_model.json")); H = M["H"]; elo = M["elo"]
rows = [r for r in json.load(open("data/saudi_raw.json")) if r[1] == "Saudi Professional League" and r[6] in ("FT", "AET", "AP") and r[4] is not None]
rows.sort(key=lambda r: (r[0], r[7]))
teams = {}
for r in rows:
    for n in (r[2], r[3]): teams[n] = norm(n)
R = {}
for n, k in teams.items():
    ppg = seed.get(k); R[n] = 1450 + 130 * ((ppg if ppg is not None else 1.0) - 1.35)      # promoted/unknown clubs seeded as 1.0 ppg
start = dict(R)
for r in rows:
    h, a = r[2], r[3]; gd = int(r[4]) - int(r[5]); e = 1 / (1 + 10 ** (-(R[h] - R[a] + H) / 400)); s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0); k_ = 20 * (1 + 0.6 * math.log(1 + abs(gd)))
    R[h] += k_ * (s - e); R[a] -= k_ * (s - e)
for n in R: elo[f"sa.1|{n}"] = round(R[n], 1)
M["saudi_through"] = rows[-1][0]; json.dump(M, open("wp/soccer_model.json", "w"))
print("games", len(rows), "teams", len(R), "through", rows[-1][0])
for n, v in sorted(R.items(), key=lambda x: -x[1]): print(f"{n:22s} seed {start[n]:.0f} -> {v:.0f}")
