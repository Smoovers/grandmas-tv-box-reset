import urllib.request, pyarrow.parquet as pq, pandas as pd, os, sys
cols=["game_id","season","week","season_type","posteam","defteam","home_team","away_team","play_type","yardline_100","down","ydstogo","goal_to_go","pass","rush","pass_touchdown","rush_touchdown","touchdown","td_team","td_player_id","passer_player_id","rusher_player_id","receiver_player_id","qb_dropback","qb_scramble","score_differential","game_seconds_remaining","two_point_attempt","interception","fumble_lost","sack","drive","fixed_drive","fixed_drive_result","wp","penalty"]
for y in range(1999,2027):
    out=f"/tmp/pbp/p{y}.parquet"
    if os.path.exists(out): continue
    try:
        f=f"/tmp/pbp/raw{y}.parquet"; urllib.request.urlretrieve(f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet", f)
        have=set(pq.ParquetFile(f).schema.names); d=pd.read_parquet(f,columns=[c for c in cols if c in have]); d.to_parquet(out); os.remove(f); print(y,len(d),flush=True)
    except Exception as e: print(y,"ERR",e,flush=True)
