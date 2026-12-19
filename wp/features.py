import numpy as np, pandas as pd
FEATS = ["sd","sec","sd_sqrt","spread","down","ytg","yl","home_poss","to_home","to_away","half","ot"]
def make(df):
    """df columns in nflverse naming -> home-perspective features."""
    hp = (df.posteam == df.home_team).astype(int) if "home_team" in df else df["home_poss"]
    sd = np.where(hp==1, df.score_differential, -df.score_differential)
    sec = df.game_seconds_remaining.clip(lower=0)
    to_h = np.where(hp==1, df.posteam_timeouts_remaining, df.defteam_timeouts_remaining)
    to_a = np.where(hp==1, df.defteam_timeouts_remaining, df.posteam_timeouts_remaining)
    X = pd.DataFrame({
        "sd": sd, "sec": sec, "sd_sqrt": sd/np.sqrt(sec+30),
        "spread": df.spread_line.fillna(0), "down": df.down.fillna(0), "ytg": df.ydstogo.fillna(0),
        "yl": df.yardline_100.fillna(50), "home_poss": hp,
        "to_home": pd.Series(to_h, index=df.index).fillna(3), "to_away": pd.Series(to_a, index=df.index).fillna(3),
        "half": (sec<=1800).astype(int), "ot": (df.qtr>=5).astype(int)})
    return X[FEATS]
