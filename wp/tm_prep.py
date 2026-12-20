"""Transfermarkt open dataset (dcaribou): games (formations, managers, referee, attendance), starting lineups with positions, appearances (minutes, goals, assists, cards).
Filtered to our leagues, 2018+, slimmed for the repo."""
import os, io, urllib.request, pandas as pd
R = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"; os.makedirs("data/tm", exist_ok=True)
def dl(n):
    p = f"/tmp/{n}"; 
    if not os.path.exists(p):
        rq = urllib.request.Request(R + n, headers={"User-Agent": "Mozilla/5.0"})
        open(p, "wb").write(urllib.request.urlopen(rq, timeout=300).read())
    return p
LG = ["GB1", "ES1", "L1", "IT1", "FR1", "NL1", "PO1", "TR1", "SC1", "BE1", "GR1"]
g = pd.read_csv(dl("games.csv.gz"), low_memory=False); print("games cols", list(g.columns)); print(g.competition_id.value_counts().head(25).to_dict())
g = g[g.competition_id.isin(LG) & (pd.to_numeric(g.season, errors="coerce") >= 2018)].copy(); print("games kept", len(g), "latest", g.date.max())
g.to_csv("data/tm/games.csv.gz", index=False, compression="gzip"); ids = set(g.game_id)
parts = []
for ch in pd.read_csv(dl("game_lineups.csv.gz"), chunksize=400000, low_memory=False):
    parts.append(ch[ch.game_id.isin(ids)][["game_id", "club_id", "type", "player_id", "position", "team_captain"]])
L = pd.concat(parts); print("lineup rows", len(L)); L.to_csv("data/tm/lineups.csv.gz", index=False, compression="gzip")
parts = []
for ch in pd.read_csv(dl("appearances.csv.gz"), chunksize=400000, low_memory=False):
    parts.append(ch[ch.game_id.isin(ids)][["game_id", "player_id", "player_club_id", "yellow_cards", "red_cards", "goals", "assists", "minutes_played"]])
A = pd.concat(parts); print("appearance rows", len(A)); A.to_csv("data/tm/appearances.csv.gz", index=False, compression="gzip")
print(g[["home_club_formation", "away_club_formation", "home_club_manager_name", "referee", "attendance"]].notna().mean().round(3).to_dict())
