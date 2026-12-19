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
