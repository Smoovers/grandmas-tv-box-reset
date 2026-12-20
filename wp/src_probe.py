import urllib.request, json, sys
T = [("fd 2026-27 E0", "https://www.football-data.co.uk/mmz4281/2627/E0.csv"), ("fd 2025-26 E0", "https://www.football-data.co.uk/mmz4281/2526/E0.csv"),
     ("fd notes", "https://www.football-data.co.uk/notes.txt"),
     ("transfermarkt games", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/games.csv.gz"), ("transfermarkt lineups", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/game_lineups.csv.gz"),
     ("transfermarkt appearances", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/appearances.csv.gz"), ("transfermarkt clubs", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/clubs.csv.gz"),
     ("understat EPL page", "https://understat.com/league/EPL/2026"), ("fbref PL", "https://fbref.com/en/comps/9/Premier-League-Stats"),
     ("FPL bootstrap", "https://fantasy.premierleague.com/api/bootstrap-static/"),
     ("open-meteo archive", "https://archive-api.open-meteo.com/v1/archive?latitude=51.5&longitude=-0.12&start_date=2026-12-01&end_date=2026-12-02&hourly=temperature_2m,precipitation,wind_speed_10m"),
     ("statsbomb competitions", "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"),
     ("skillcorner open", "https://raw.githubusercontent.com/SkillCorner/opendata/master/README.md"), ("metrica", "https://raw.githubusercontent.com/metrica-sports/sample-data/master/README.md"),
     ("espn injuries eng.1", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams/359/injuries"), ("espn teams eng.1", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams")]
for n, u in T:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}); r = urllib.request.urlopen(req, timeout=25); b = r.read(400)
        print("OK  ", n, r.status, r.headers.get("Content-Length") or "?", "|", b[:140].decode("utf8", "replace").replace("\n", " "))
    except Exception as e: print("FAIL", n, str(e)[:80])
