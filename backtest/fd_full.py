"""football-data.co.uk, ALL columns (shots, corners, fouls, cards, referee, xG where present, odds kept only as a yardstick), main leagues 2012-13 .. current 2026-27."""
import io, os, time, urllib.request, urllib.error, pandas as pd
H = "https://www.football-data.co.uk"; UA = {"User-Agent": "Mozilla/5.0 (research script)"}
def get(u):
    for i in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(2 * (i + 1))
        except Exception: time.sleep(2 * (i + 1))
MAIN = "E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1".split(); out = []
for y in range(2012, 2027):
    s = f"{y%100:02d}{(y+1)%100:02d}"; n = 0
    for d in MAIN:
        b = get(f"{H}/mmz4281/{s}/{d}.csv")
        if not b: continue
        try:
            df = pd.read_csv(io.BytesIO(b), encoding="latin-1", on_bad_lines="skip", low_memory=False); df["season"] = y; df = df.dropna(subset=["HomeTeam", "AwayTeam"]); out.append(df); n += len(df)
        except Exception as e: print("parse fail", s, d, str(e)[:60])
    print("season", s, n, flush=True)
A = pd.concat(out, ignore_index=True, sort=False); A.columns = [c.replace("\u00ef\u00bb\u00bf", "").replace("\ufeff", "") for c in A.columns]; A = A.loc[:, ~A.columns.duplicated()] if A.columns.duplicated().any() and False else A; A["Date"] = pd.to_datetime(A.Date, dayfirst=True, errors="coerce", format="mixed")
A = A.dropna(subset=["Date", "FTHG", "FTAG"]); print("matches", len(A), A.Date.min().date(), A.Date.max().date(), "columns", len(A.columns))
print("latest per division:", A.groupby("Div").Date.max().dt.date.astype(str).to_dict())
os.makedirs("data", exist_ok=True); A.to_csv("data/fd_full.csv.gz", index=False, compression="gzip"); print("MB", round(os.path.getsize("data/fd_full.csv.gz") / 1e6, 1))
