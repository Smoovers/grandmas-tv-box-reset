#!/bin/sh
# Download the data wp/props_nfl.py needs (works from the sandbox): nflverse weekly player stats 2016-2026 + nfldata games (closing spread/total).
mkdir -p /tmp/props && cd /tmp/props
for s in 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026; do curl -sL -o stats_player_week_$s.csv "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_$s.csv"; done
curl -sL -o games.csv "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
for s in 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026; do curl -sL -o injuries_$s.csv "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_$s.csv"; done
