"""Download football-data.co.uk (main leagues 2002-03.. + 'extra' leagues) into one compact file."""
import io, os, sys, time, urllib.request, urllib.error, pandas as pd, numpy as np
H="https://www.football-data.co.uk"
UA={"User-Agent":"Mozilla/5.0 (research script)"}
def get(u):
    for i in range(3):
        try:
            req=urllib.request.Request(u,headers=UA); return urllib.request.urlopen(req,timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(2*(i+1))
        except Exception: time.sleep(2*(i+1))
    return None
rd=lambda b:pd.read_csv(io.BytesIO(b),encoding="latin-1",on_bad_lines="skip",low_memory=False)
MAIN="E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1".split()
EXTRA="ARG AUT BRA CHN DNK FIN IRL JPN MEX NOR POL ROU RUS SWE SWZ USA".split()
keep=["Div","Date","HomeTeam","AwayTeam","FTHG","FTAG","FTR","HTHG","HTAG","B365H","B365D","B365A","PSH","PSD","PSA","PSCH","PSCD","PSCA","AvgH","AvgD","AvgA","AvgCH","AvgCD","AvgCA","MaxH","MaxD","MaxA"]
out=[]; log=[]
for y in range(2002,2026):
    s=f"{y%100:02d}{(y+1)%100:02d}"
    for d in MAIN:
        b=get(f"{H}/mmz4281/{s}/{d}.csv")
        if not b: continue
        try:
            df=rd(b); df=df[[c for c in keep if c in df.columns]].copy(); df["season"]=y; df["src"]="main"; out.append(df); log.append((s,d,len(df)))
        except Exception as e: print("parse fail",s,d,str(e)[:60])
    print("season",s,"files so far",len(log),flush=True)
for c in EXTRA:
    b=get(f"{H}/new/{c}.csv")
    if not b: print("extra missing",c); continue
    try:
        df=rd(b); ren={"Home":"HomeTeam","Away":"AwayTeam","HG":"FTHG","AG":"FTAG","Res":"FTR","PH":"PSH","PD":"PSD","PA":"PSA","AvgH":"AvgCH","AvgD":"AvgCD","AvgA":"AvgCA"}
        df=df.rename(columns=ren); df["Div"]=c; df["season"]=pd.to_numeric(df.get("Season"),errors="coerce")
        df=df[[x for x in keep+["season","Country","League"] if x in df.columns]].copy(); df["src"]="extra"; out.append(df); log.append(("extra",c,len(df)))
    except Exception as e: print("parse fail extra",c,str(e)[:60])
A=pd.concat(out,ignore_index=True,sort=False); A["Date"]=pd.to_datetime(A.Date,dayfirst=True,errors="coerce",format="mixed")
A=A.dropna(subset=["Date","HomeTeam","AwayTeam","FTHG","FTAG"]); print("matches",len(A),"divisions",A.Div.nunique(),A.Date.min().date(),A.Date.max().date())
print(A.groupby("Div").size().sort_values(ascending=False).to_dict())
print("with HT:",int(A.HTHG.notna().sum()),"| with closing odds:",int(A[["PSCH","AvgCH"]].notna().any(axis=1).sum()),"| any odds:",int(A[["B365H","PSH","AvgH","AvgCH","PSCH"]].notna().any(axis=1).sum()))
os.makedirs("data",exist_ok=True); A.to_csv("data/fd_matches.csv.gz",index=False,compression="gzip"); print("size MB",round(os.path.getsize("data/fd_matches.csv.gz")/1e6,1))
