"""Common evaluation adapter for actual external baseline outputs (not substitutes).
JSONL format: id matching held-out record, segments OR gps for coordinate baselines.
"""
import argparse
from pathlib import Path
from config import *
from utils import read_json,read_jsonl,write_json,write_csv
from metrics import Metrics
from map_matching import Matcher

BASELINES=("DP-TrajGAN","LGAN-DP","RNC-DP","LSTM-TrajGAN","ST-TrajGAN","Diff-RNTraj")
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=DATASETS,required=True);p.add_argument("--method",choices=BASELINES,required=True)
    p.add_argument("--predictions",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--road",type=Path);p.add_argument("--test",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--epsilon",type=float,choices=PRIVACY_BUDGETS)
    a=p.parse_args();base=DATA/a.dataset
    if (a.method in BASELINES[:3]) != (a.epsilon is not None): raise ValueError("Match baseline family to nominal privacy budget")
    road=read_json((a.road or base/"road")/"graph.json");matcher=Matcher(road);metrics=Metrics(road)
    test=read_jsonl(a.test or base/"test.jsonl");pred=read_jsonl(a.predictions)
    by_id={}
    for r in pred:
        if r["id"] in by_id:raise ValueError("Duplicate prediction id")
        by_id[r["id"]]=r if "segments" in r else matcher.match(r)
    real=[];fake=[]
    for r in test:
        s=by_id.get(r["id"])
        if s and MIN_SEGMENTS<=len(s["segments"])<=MAX_SEGMENTS:
            real.append(r["segments"]);fake.append(s["segments"])
    result=metrics.evaluate(real,fake);result.update({"method":a.method,"input_pairs":len(test),"generation_success":len(real)/len(test)})
    result["model"]={"dataset":a.dataset,"variant":a.method,"target_epsilon":a.epsilon,"seed":a.seed,"graph_id":road["graph_id"]}
    write_json(a.out,result)
    write_csv(a.out.with_suffix(".csv"),[{**result["model"],**{k:v for k,v in result.items() if k!="model"}}])
if __name__=="__main__":main()
