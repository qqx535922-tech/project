"""Read native T-Drive, GeoLife PLT and Porto train.csv formats."""
import argparse, ast
from pathlib import Path
import numpy as np
import pandas as pd
from config import *
from utils import haversine_distance, write_jsonl, write_json

def source_frames(dataset, root):
    root = Path(root)
    if dataset == "tdrive":
        for p in sorted(root.rglob("*.txt")):
            df = pd.read_csv(p, header=None, names=["id","time","lng","lat"], on_bad_lines="skip")
            for uid, g in df.groupby("id"):
                yield f"{p.relative_to(root)}:{uid}", g
    elif dataset == "geolife":
        for p in sorted(root.rglob("*.plt")):
            df = pd.read_csv(p, skiprows=6, header=None, names=["lat","lng","zero","alt","days","date","clock"], on_bad_lines="skip")
            df["time"] = df.date.astype(str)+" "+df.clock.astype(str)
            yield str(p.relative_to(root)), df
    elif dataset == "porto":
        files = [root] if root.is_file() else sorted(root.rglob("train.csv"))
        for p in files:
            for chunk in pd.read_csv(p,chunksize=10000):
                for row in chunk.itertuples(index=False):
                    if str(getattr(row,"MISSING_DATA",False)).lower() in {"true","1"}: continue
                    points = ast.literal_eval(row.POLYLINE)
                    if not points: continue
                    # Porto timestamps are Unix UTC; condition on local city clock.
                    times = pd.to_datetime(int(row.TIMESTAMP)+15*np.arange(len(points)),unit="s",utc=True).tz_convert("Europe/Lisbon").tz_localize(None)
                    yield str(row.TRIP_ID),pd.DataFrame({"lng":[v[0] for v in points],"lat":[v[1] for v in points],"time":times})

def clean(df, bbox):
    df = df[["time","lng","lat"]].copy()
    df["time"] = pd.to_datetime(df.time,errors="coerce")
    for c in ("lng","lat"): df[c] = pd.to_numeric(df[c],errors="coerce")
    w,s,e,n = bbox
    df = df.dropna().sort_values("time").drop_duplicates("time")
    df = df[df.lng.between(w,e)&df.lat.between(s,n)]
    # Reject points with implausible speed relative to last retained point.
    kept = []
    for row in df.itertuples(index=False):
        if kept:
            prev=kept[-1]; dt=(row.time-prev.time).total_seconds()
            if 0 < dt <= GAP_SECONDS:
                speed=float(haversine_distance(prev.lat,prev.lng,row.lat,row.lng))*3600/dt
                if speed > MAX_SPEED: continue
        kept.append(row)
    parts=[]; cur=[]
    for row in kept:
        if cur and (row.time-cur[-1].time).total_seconds()>GAP_SECONDS:
            parts.append(cur); cur=[]
        cur.append(row)
    if cur: parts.append(cur)
    for part in parts:
        if len(part)>=2:
            yield [{"lng":float(r.lng),"lat":float(r.lat),"time":r.time.isoformat()} for r in part]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--raw",type=Path,required=True); p.add_argument("--out",type=Path)
    a=p.parse_args()
    if not a.raw.exists(): raise FileNotFoundError(a.raw)
    stats={"dataset":a.dataset,"source_records":0,"clean_trips":0,"gps_points":0}
    def rows():
        for uid,frame in source_frames(a.dataset,a.raw):
            stats["source_records"]+=1
            for i,points in enumerate(clean(frame,DATASETS[a.dataset]["bbox"])):
                stats["clean_trips"]+=1; stats["gps_points"]+=len(points)
                yield {"id":f"{uid}:{i}","gps":points}
    out=a.out or DATA/a.dataset/"gps.jsonl"
    write_jsonl(out,rows())
    if not stats["clean_trips"]: raise ValueError("No valid GPS trips; check input format and region")
    write_json(out.parent/"preprocess_stats.json",stats)
if __name__=="__main__": main()
