"""Props v2: receptions prop (WR/TE/RB) with the v1 recipe (teammate-out usage shift + rolling 2-season distribution), out of time per season 2023..2026.
Reuses wp/props_nfl_v1.py unchanged, only swaps the stat list. Lines 0.8..1.25x rolling mean (x.5). Usage: python3 wp/props_nfl_v2.py"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import props_nfl as P0, props_nfl_v1 as V1
P0.STATS = {"receptions": (("WR", "TE", "RB"), "targets", 2.5)}
V1.run()
