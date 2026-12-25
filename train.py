"""Alternating training. Private data enters only discriminator's DP real gradient."""
import argparse, secrets, time, platform, csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from config import *
from utils import read_json, read_jsonl, write_json
from models import Generator, Discriminator
from privacy import epsilon, calibrate, private_real_gradient

def public_conditions(neighbors, size, rng, starts=None):
    # Public and externally specified independent of training trajectories.
    if starts is None: starts=np.array([i for i,n in enumerate(neighbors) if n],dtype=np.int64)
    if len(starts)==0: raise ValueError("No public outgoing edges")
    conditions=[]
    for _ in range(size):
        k=int(rng.integers(MIN_SEGMENTS,MAX_SEGMENTS+1))
        hour=int(rng.integers(24)); day=int(rng.integers(7))
        conditions.append({"start":int(rng.choice(starts)),"length":k,"hour":[hour]*(k-1),"day":[day]*(k-1)})
    return conditions

def condition(row):
    return {"start":row["segments"][0],"length":len(row["segments"]),"hour":row["hour"][:-1],"day":row["day"][:-1]}

def load_graph(path):
    road=read_json(Path(path)/"graph.json")
    x=np.load(Path(path)/"features.npy")
    if len(x)!=len(road["neighbors"]): raise ValueError("Graph feature mismatch")
    return road,x

def generate_public(model,neighbors,size,rng,grad,starts):
    with torch.set_grad_enabled(grad):
        seqs,logs,valid=model.generate(public_conditions(neighbors,size,rng,starts))
    keep=valid.nonzero().flatten()
    return [seqs[i] for i in keep.tolist()],logs,keep

def train(args):
    base=DATA/args.dataset; road,x=load_graph(args.road or base/"road")
    train_rows=read_jsonl(args.train or base/"train.jsonl")
    if args.train is None and (base/"split.json").exists():
        prepared=read_json(base/"split.json")
        if prepared["graph_id"]!=road["graph_id"]:raise ValueError("Split graph mismatch")
    real=[r["segments"] for r in train_rows]
    if any(not MIN_SEGMENTS<=len(s)<=MAX_SEGMENTS or min(s)<0 or max(s)>=len(x) for s in real):raise ValueError("Invalid private record")
    # n is a PUBLIC predetermined reference size, not derived from private cardinality.
    n=args.public_n or DATASETS[args.dataset]["n"]
    if n<BATCH: raise ValueError("Public N must be >= batch size")
    if args.epochs<=0: raise ValueError("epochs must be positive")
    q=BATCH/n; steps_per_epoch=int(np.ceil(n/BATCH)); total=steps_per_epoch*args.epochs
    delta=1/(10*n)
    sigma=None if args.epsilon is None else calibrate(q,total,delta,args.epsilon)
    if args.sigma is not None:
        if sigma is None: raise ValueError("--sigma requires --epsilon")
        sigma=args.sigma
        if sigma<=0 or epsilon(q,sigma,total,delta)>args.epsilon: raise ValueError("Noise insufficient under chosen accountant")
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    device=torch.device(args.device)
    # Separate secret randomness for DP sampling and noise; do not publish these seeds.
    private_rng=np.random.default_rng(secrets.randbits(128))
    noise_rng=torch.Generator(device=device);noise_rng.manual_seed(secrets.randbits(63))
    starts=np.array([i for i,ns in enumerate(road["neighbors"]) if ns],dtype=np.int64)
    g=Generator(x,road["neighbors"],args.variant).to(device)
    d=Discriminator(len(x)).to(device)
    go=torch.optim.Adam(g.parameters(),lr=LR,betas=BETAS)
    do=torch.optim.Adam(d.parameters(),lr=LR,betas=BETAS)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    # Logs derive ONLY from generated trajectories and trained DP state, never from raw private losses.
    fields=("epoch","step","generator_loss","discriminator_fake_loss","generation_success","epsilon","seconds")
    log_path=out/"training_log.csv"
    with log_path.open("w",encoding="utf-8",newline="") as f: csv.DictWriter(f,fieldnames=fields).writeheader()
    write_json(out/"run_config.json",{"dataset":args.dataset,"variant":args.variant,"seed":args.seed,
        "graph_id":road["graph_id"],"public_n":n,"q":q,"epochs":args.epochs,"steps":total,
        "sigma":sigma,"target_epsilon":args.epsilon,"delta":delta if sigma is not None else None,
        "batch":BATCH,"clip":CLIP,"lr":LR,"betas":list(BETAS),"device":str(device),
        "python":platform.python_version(),"torch":torch.__version__,
        "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None})
    epoch_start=time.perf_counter(); g_sum=d_sum=success_sum=0.; fake_steps=0
    for step in range(total):
        # Independent Bernoulli draws per trajectory, including empty batches.
        selected=private_rng.random(len(real))<q
        batch=[s for s,yes in zip(real,selected) if yes]
        fake,_,_=generate_public(g,road["neighbors"],BATCH,rng,False,starts)
        do.zero_grad(set_to_none=True)
        if sigma is not None:
            private_real_gradient(d,batch,BATCH,sigma,noise_generator=noise_rng)
        elif batch:
            (F.softplus(-d(batch)).sum()/BATCH).backward()
        if fake:
            fake_loss=F.softplus(d(fake)).mean()
            d_sum+=float(fake_loss.detach());fake_steps+=1
            fake_loss.backward()
        do.step()
        # Eq. (18): discrete categorical action log-probabilities, no argmax gradient fiction.
        d.requires_grad_(False)
        go.zero_grad(set_to_none=True)
        fake,logs,keep=generate_public(g,road["neighbors"],BATCH,rng,True,starts)
        # A public dead-end penalty extends Eq. (18) to failed episodes.
        # On completed trajectories, the cost is exactly -log D(S).
        with torch.no_grad():
            cost=torch.full_like(logs,DEAD_END_PENALTY)
            if fake: cost[keep]=F.softplus(-d(fake))
        g_sum+=float(cost.mean());success_sum+=len(fake)/BATCH
        if logs.requires_grad:
            (cost*logs).mean().backward()
            go.step()
        d.requires_grad_(True)
        if (step+1)%steps_per_epoch==0:
            row={"epoch":(step+1)//steps_per_epoch,"step":step+1,"generator_loss":g_sum/steps_per_epoch,
                "discriminator_fake_loss":d_sum/fake_steps if fake_steps else None,
                "generation_success":success_sum/steps_per_epoch,
                "epsilon":epsilon(q,sigma,step+1,delta) if sigma is not None else None,
                "seconds":time.perf_counter()-epoch_start}
            with log_path.open("a",encoding="utf-8",newline="") as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
            print(f"epoch {row['epoch']}/{args.epochs}, generator_loss={row['generator_loss']:.5f}, epsilon={row['epsilon']}",flush=True)
            epoch_start=time.perf_counter();g_sum=d_sum=success_sum=0.;fake_steps=0
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    meta={"dataset":args.dataset,"variant":args.variant,"seed":args.seed,"graph_id":road["graph_id"],"public_n":n,
        "q":q,"steps":total,"epochs":args.epochs,"sigma":sigma,"delta":delta if sigma is not None else None,
        "target_epsilon":args.epsilon,"epsilon":epsilon(q,sigma,total,delta) if sigma is not None else None}
    torch.save({"generator":g.state_dict(),"meta":meta},out/"generator.pt")
    torch.save({"discriminator":d.state_dict(),"meta":meta},out/"discriminator.pt")
    write_json(out/"privacy.json",meta)

def parser():
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True,choices=DATASETS);p.add_argument("--road",type=Path);p.add_argument("--train",type=Path)
    p.add_argument("--variant",choices=["full","no_gat","no_attention"],default="full")
    p.add_argument("--epsilon",type=float,choices=[.5,1.],default=None,help="omit for non-DP")
    p.add_argument("--sigma",type=float);p.add_argument("--public-n",type=int);p.add_argument("--epochs",type=int,default=EPOCHS)
    p.add_argument("--seed",type=int,default=SEEDS[0]);p.add_argument("--device",default="cuda");p.add_argument("--out",required=True,type=Path)
    return p
if __name__=="__main__":train(parser().parse_args())
