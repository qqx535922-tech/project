"""Paired held-out generation and utility metrics, independent public pool for MIA."""
import argparse
from pathlib import Path
import numpy as np
import torch
from config import *
from train import load_graph, condition, public_conditions
from models import Generator
from metrics import Metrics
from utils import read_jsonl, write_json,write_jsonl,read_json,write_csv

def load_model(checkpoint,roadpath,device):
    road,x=load_graph(roadpath)
    saved=torch.load(checkpoint,map_location=device,weights_only=True)
    if saved["meta"]["graph_id"]!=road["graph_id"]:raise ValueError("Checkpoint road vocabulary mismatch")
    model=Generator(x,road["neighbors"],saved["meta"]["variant"]).to(device)
    model.load_state_dict(saved["generator"]);model.eval()
    return model,road,saved["meta"]

@torch.no_grad()
def sample(model,conditions,hard_mask=True,seed=42,batch_size=EVAL_BATCH):
    torch.manual_seed(seed)
    result=[]
    for i in range(0,len(conditions),batch_size):
        seqs,_,ok=model.generate(conditions[i:i+batch_size],hard_mask)
        result.extend([s if v else None for s,v in zip(seqs,ok.tolist())])
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=DATASETS,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--road",type=Path);p.add_argument("--test",type=Path);p.add_argument("--train",type=Path);p.add_argument("--mia",action="store_true")
    p.add_argument("--mia-size",type=int,default=MIA_SIZE);p.add_argument("--pool-size",type=int,default=PUBLIC_POOL_SIZE)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--device",default="cuda");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();base=DATA/a.dataset
    g,road,meta=load_model(a.checkpoint,a.road or base/"road",a.device);m=Metrics(road)
    if meta["dataset"]!=a.dataset:raise ValueError("Checkpoint dataset mismatch")
    if a.test is None and (base/"split.json").exists() and read_json(base/"split.json")["graph_id"]!=road["graph_id"]:raise ValueError("Split graph mismatch")
    test=read_jsonl(a.test or base/"test.jsonl")
    fake=sample(g,[condition(r) for r in test],seed=a.seed)
    pairs=[(r,s) for r,s in zip(test,fake) if s is not None]
    if not pairs: raise ValueError("No successful generations")
    output=m.evaluate([r["segments"] for r,s in pairs],[s for r,s in pairs])
    output.update({"input_pairs":len(test),"generation_success":len(pairs)/len(test),"model":meta})
    a.out.mkdir(parents=True,exist_ok=True)
    # These paired outputs contain test-derived conditions; keep in evaluation workspace,
    # not in a purported differentially private release.
    write_jsonl(a.out/"paired.jsonl",({"id":r["id"],"segments":s} for r,s in pairs))
    if a.mia:
        train=read_jsonl(a.train or base/"train.jsonl")
        n=min(len(train),len(test),a.mia_size)
        if n<1: raise ValueError("MIA requires candidates")
        rng=np.random.default_rng(a.seed)
        mem=[train[i]["segments"] for i in rng.choice(len(train),n,replace=False)]
        non=[test[i]["segments"] for i in rng.choice(len(test),n,replace=False)]
        pool=[s for s in sample(g,public_conditions(road["neighbors"],a.pool_size,rng),seed=a.seed+1) if s is not None]
        output["MIA_AUC"]=m.mia(mem,non,pool);output["MIA_candidates_per_class"]=n;output["MIA_pool_size"]=len(pool)
    write_json(a.out/"metrics.json",output)
    write_csv(a.out/"metrics.csv",[{**meta,**{k:v for k,v in output.items() if k!="model"}}])
if __name__=="__main__":main()
