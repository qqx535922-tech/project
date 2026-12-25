"""Generate releasable synthetic sequences with public or external conditions only."""
import argparse
from pathlib import Path
import numpy as np
from config import DATA, DATASETS
from evaluate import load_model,sample
from train import public_conditions
from utils import read_jsonl,write_jsonl

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=DATASETS,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--road",type=Path);p.add_argument("--conditions",type=Path,help="externally provided PUBLIC conditions JSONL")
    p.add_argument("--count",type=int,default=1000);p.add_argument("--seed",type=int,default=42);p.add_argument("--device",default="cuda");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();g,road,meta=load_model(a.checkpoint,a.road or DATA/a.dataset/"road",a.device)
    rng=np.random.default_rng(a.seed)
    conditions=read_jsonl(a.conditions) if a.conditions else public_conditions(road["neighbors"],a.count,rng)
    predictions=sample(g,conditions,seed=a.seed)
    write_jsonl(a.out,({"segments":s} for s in predictions if s is not None))
    print(f"Generated {sum(s is not None for s in predictions)}/{len(conditions)} public-conditioned trajectories")
if __name__=="__main__":main()
