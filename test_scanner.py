import scanner as s

# fee: 85c -> 0.07*0.85*0.15 = 0.0089 -> 1c ; 50c -> 1.75c -> 2c
assert s.fee(0.85) == 0.01 and s.fee(0.50) == 0.02 and s.fee(0.16) == 0.01

# devig: Seahawks -470/+360 -> decimals 1.2128 / 4.60 -> ~79.1% (matches hand calc)
p = s.devig_pair(1 + 100 / 470, 1 + 360 / 100)
assert abs(p[0] - 0.7914) < 0.001, p

game = {"home_team": "Philadelphia Eagles", "away_team": "Seattle Seahawks", "bookmakers": [
    {"markets": [{"key": "h2h", "outcomes": [
        {"name": "Seattle Seahawks", "price": 1 + 100 / 470}, {"name": "Philadelphia Eagles", "price": 4.60}]}]},
    {"markets": [{"key": "h2h", "outcomes": [
        {"name": "Seattle Seahawks", "price": 1 + 100 / 585}, {"name": "Philadelphia Eagles", "price": 5.35}]}]},
    {"markets": [{"key": "h2h", "outcomes": [
        {"name": "Seattle Seahawks", "price": 1 + 100 / 520}, {"name": "Philadelphia Eagles", "price": 4.9}]}]}]}
fp = s.fair_probs(game)
assert 0.79 < fp["Seattle Seahawks"] < 0.83 and fp["_books"] == 3, fp

# today's real case: Seahawks YES at 85c vs ~81% fair -> negative edge; Eagles 16c vs ~19% -> ~+2 pts (below the 4-pt bar)
assert s.edge(fp["Seattle Seahawks"], 0.85) < 0
e_phi = s.edge(fp["Philadelphia Eagles"], 0.16)
assert 0.0 < e_phi < s.MIN_EDGE, e_phi

# sizing: $2 cap at 40c+2c fee -> 4 contracts; cap room of $0.50 -> 1 contract at 40c
assert s.contracts_for(0.40, 99) == 4 and s.contracts_for(0.40, 0.50) == 1 and s.contracts_for(0.40, 0.10) == 0

# price parsing: dollars, strings, cents
assert s.price({"yes_ask_dollars": "0.8500"}, "yes_ask") == 0.85 and s.price({"yes_ask": 85}, "yes_ask") == 0.85
print("all checks passed")

# ---- name matching (Kalshi yes_sub_title vs Odds API names)
yes = [("Vallecano", "Rayo Vallecano"), ("Frankfurt", "Eintracht Frankfurt"), ("Hamburg", "Hamburger SV"),
       ("FC Köln", "1. FC Köln"), ("Union Berlin", "1. FC Union Berlin"), ("Stade Rennais", "Stade Rennais FC"),
       ("Stade Rennais", "Rennes"), ("New York R", "New York Rangers"), ("Los Angeles", "Los Angeles Kings"),
       ("Tampa Bay", "Tampa Bay Lightning"), ("Los Angeles L", "Los Angeles Lakers"),
       ("Golden State", "Golden State Warriors"), ("Los Angeles C", "Los Angeles Chargers"),
       ("Los Angeles R", "Los Angeles Rams"), ("Coventry", "Coventry City"), ("Santander", "Racing Santander"),
       ("Inter Milano", "Inter Milan"), ("Paris Saint-Germain", "Paris Saint Germain")]
no = [("New York R", "New York Islanders"), ("Los Angeles L", "Los Angeles Clippers"),
      ("Los Angeles R", "Los Angeles Chargers"), ("Chelsea", "Chester City"), ("Seattle", "Philadelphia Eagles")]
for a, b in yes: assert s.name_match(a, b), (a, b)
for a, b in no: assert not s.name_match(a, b), (a, b)

# ---- 3-way devig: soccer
def book(h, d, a):
    return {"markets": [{"key": "h2h", "outcomes": [{"name": "Aston Villa", "price": h},
            {"name": "Draw", "price": d}, {"name": "Leeds United", "price": a}]}]}
fp3 = s.fair_probs({"home_team": "Aston Villa", "away_team": "Leeds United",
                    "bookmakers": [book(2.10, 3.40, 3.60), book(2.05, 3.50, 3.70), book(2.15, 3.30, 3.55)]})
assert abs(sum(v for k, v in fp3.items() if k != "_books") - 1) < 1e-9 and 0.25 < fp3["Draw"] < 0.30, fp3

# ---- Kalshi event grouping + game matching incl. the Tie market
mk = lambda t, sub, a: {"ticker": t, "event_ticker": t.rsplit("-", 1)[0], "yes_sub_title": sub, "yes_ask_dollars": a}
ev = s.group_events([mk("KXEPLGAME-26DEC26AVLLEE-AVL", "Aston Villa", "0.45"), mk("KXEPLGAME-26DEC26AVLLEE-LEE", "Leeds United", "0.30"),
                     mk("KXEPLGAME-26DEC26AVLLEE-TIE", "Tie", "0.27")])
game = {"home_team": "Aston Villa", "away_team": "Leeds United", "commence_time": "2026-12-26T15:00:00Z", "probs": fp3}
m = s.match_game(game, ev)
assert m and set(m) == {"Aston Villa", "Leeds United", "Draw"} and m["Draw"]["ticker"].endswith("-TIE"), m
assert s.match_game({**game, "commence_time": "2026-12-30T15:00:00Z"}, ev) is None  # wrong date -> no match
print("name matching, 3-way devig and event matching passed")
