import urllib.request, json, sys
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36", "Accept": "application/json"}
def g(u, n=700):
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=25); b = r.read().decode("utf8", "ignore"); print("OK ", r.status, u, "\n    ", b[:n].replace("\n", " ")); return b
    except Exception as e: print("ERR", u, str(e)[:120])
g("https://www.thesportsdb.com/api/v1/json/3/livescore.php?s=Soccer")
g("https://api.sofascore.com/api/v1/sport/football/events/live")
g("https://www.fotmob.com/api/matches?date=20261220")
g("https://api.football-data.org/v4/matches")
g("https://api.openligadb.de/getmatchdata/bl1")
g("https://api.elections.kalshi.com/trade-api/v2/live_data/milestone/x")
b = g("https://api.elections.kalshi.com/trade-api/v2/milestones?limit=5&category=soccer", 600)
g("https://api.elections.kalshi.com/trade-api/v2/milestones?limit=5&type=soccer_match", 900)
g("https://v3.football.api-sports.io/fixtures?live=all")
g("https://www.scorebat.com/video-api/v3/")
g("https://prod-public-api.livescore.com/v1/api/app/live/soccer/0?locale=en")
