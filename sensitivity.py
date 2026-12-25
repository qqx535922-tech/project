"""Paper IV-G: 300 fixed held-out trips; same checkpoint; mask toggle only."""
import argparse
from pathlib import Path
import copy
import numpy as np
from config import *
from evaluate import load_model,sample
from map_matching import Matcher
from train import condition
from metrics import Metrics
from utils import read_jsonl,write_json,write_csv

def perturb(record,setting,matcher,rng):
    r=copy.deepcopy(record);gps=r["gps"]
    if setting in ("Down-2","Down-4"):
        step=int(setting[-1]);indices=sorted(set(range(0,len(gps),step))|{len(gps)-1})
        r["gps"]=[gps[i] for i in indices]
    elif setting=="GPS Noise":
        for p in gps:
            x,y=matcher.project.transform(p["lng"],p["lat"])
            dx,dy=rng.normal(0,GPS_NOISE_M,2)
            p["lng"],p["lat"]=matcher.inverse.transform(x+dx,y+dy)
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=DATASETS,required=True);p.add_argument("--checkpoint",type=Path,nargs="+",required=True,help="three full-model epsilon=.5 checkpoints")
    p.add_argument("--road",type=Path);p.add_argument("--gps",type=Path);p.add_argument("--test",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--seed",type=int,default=42);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();base=DATA/a.dataset
    if len(a.checkpoint)!=3: raise ValueError("Provide three independent checkpoints")
    models=[];road=None
    for cp in a.checkpoint:
        g,r,meta=load_model(cp,a.road or base/"road","cpu")
        if meta["dataset"]!=a.dataset:raise ValueError("Checkpoint dataset mismatch")
        if meta["target_epsilon"]!=.5 or meta["variant"]!="full":raise ValueError("Full model at epsilon=.5 required")
        if road and road["graph_id"]!=r["graph_id"]:raise ValueError("Graph mismatch")
        road=r;models.append((g,meta))
    if len({meta["seed"] for _,meta in models})!=3:raise ValueError("Three distinct seeds required")
    matcher=Matcher(road);metric=Metrics(road)
    test=read_jsonl(a.test or base/"test.jsonl");gps={r["id"]:r for r in read_jsonl(a.gps or base/"gps.jsonl")}
    if len(test)<SENSITIVITY_SIZE:raise ValueError("Need at least 300 held-out trajectories")
    rng=np.random.default_rng(a.seed)
    refs=[test[i] for i in rng.choice(len(test),SENSITIVITY_SIZE,replace=False)]
    if any(r["id"] not in gps for r in refs):raise ValueError("Missing raw observations for test trajectories")
    result=[]
    for setting in ("Original","Down-2","Down-4","GPS Noise"):
        mapped=[]
        for ref in refs:
            r=matcher.match(perturb(gps[ref["id"]],setting,matcher,rng))
            if r and MIN_SEGMENTS<=len(r["segments"])<=MAX_SEGMENTS:mapped.append((ref,r))
        row={"GPS_setting":setting,"MSR_percent":len(mapped)/SENSITIVITY_SIZE*100,
             "Mapped_HD_km":float(np.mean([metric.hd(ref["segments"],r["segments"]) for ref,r in mapped])) if mapped else None,"runs":[]}
        for g,meta in models:
            if not mapped:continue
            conditions=[condition(r) for ref,r in mapped]
            g.to(a.device)
            try:
                on=sample(g,conditions,True,meta["seed"])
                off=sample(g,conditions,False,meta["seed"])
            finally:
                g.to("cpu")
            common=[(ref["segments"],x,y) for (ref,r),x,y in zip(mapped,on,off) if x is not None and y is not None]
            if not common:continue
            ref,x,y=map(list,zip(*common))
            row["runs"].append({"seed":meta["seed"],"pairs":len(common),
                "ON_ITR":metric.itr(x),"OFF_ITR":metric.itr(y),
                "ON_HD":float(np.mean([metric.hd(a,b) for a,b in zip(ref,x)])),
                "OFF_HD":float(np.mean([metric.hd(a,b) for a,b in zip(ref,y)]))})
        for key in ("ON_ITR","OFF_ITR","ON_HD","OFF_HD"):
            row[key]=float(np.mean([r[key] for r in row["runs"]])) if row["runs"] else None
        result.append(row)
    write_json(a.out,result)
    write_csv(a.out.with_suffix(".csv"),[{k:v for k,v in r.items() if k!="runs"} for r in result])
    write_csv(a.out.with_name(a.out.stem+"_runs.csv"),[{"GPS_setting":r["GPS_setting"],**run} for r in result for run in r["runs"]])
if __name__=="__main__":main()
