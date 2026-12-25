"""Gaussian emissions + network-distance transitions + Viterbi decoding."""
import argparse, math
from pathlib import Path
from functools import lru_cache
from datetime import datetime
import networkx as nx
import numpy as np
from shapely.geometry import Point, LineString
from shapely.strtree import STRtree
from pyproj import Transformer
from config import *
from utils import read_json, iter_jsonl, write_jsonl, write_json, sha256_file

class Matcher:
    def __init__(self, road):
        self.road=road; self.segs=road["segments"]
        self.lines=[LineString(s["xy"]) for s in self.segs]
        self.tree=STRtree(self.lines)
        self.project=Transformer.from_crs("EPSG:4326",road["crs"],always_xy=True)
        self.inverse=Transformer.from_crs(road["crs"],"EPSG:4326",always_xy=True)
        self.net=nx.DiGraph()
        for s in self.segs:
            u,v,w=s["u"],s["v"],s["length"]
            if not self.net.has_edge(u,v) or self.net[u][v]["weight"]>w:
                self.net.add_edge(u,v,weight=w)
    @lru_cache(maxsize=200000)
    def route(self,u,v):
        try: return nx.shortest_path_length(self.net,u,v,weight="weight")
        except (nx.NetworkXNoPath,nx.NodeNotFound): return math.inf
    def candidates(self,p):
        ids=self.tree.query(p,predicate="dwithin",distance=HMM_RADIUS)
        result=[]
        for i in ids:
            i=int(i); line=self.lines[i]; d=line.distance(p)
            offset=line.project(p)/max(line.length,1e-9)*self.segs[i]["length"]
            result.append((i,d,offset))
        return sorted(result,key=lambda x:(x[1],x[0]))[:HMM_CANDIDATES]
    def transition(self,a,b):
        i,_,x=a; j,_,y=b
        if i==j and y>=x: return y-x
        si,sj=self.segs[i],self.segs[j]
        return si["length"]-x+self.route(si["v"],sj["u"])+y
    def match(self,record):
        gps=record["gps"]
        if len(gps)<2: return None
        points=[Point(*self.project.transform(p["lng"],p["lat"])) for p in gps]
        candidates=[self.candidates(p) for p in points]
        if any(not c for c in candidates): return None
        scores=np.array([-x[1]**2/(2*HMM_SIGMA**2) for x in candidates[0]])
        backs=[]
        for t in range(1,len(points)):
            straight=points[t].distance(points[t-1])
            prev,cur=candidates[t-1:t+1]
            mat=np.array([[scores[i]-abs(self.transition(a,b)-straight)/HMM_BETA for b in cur] for i,a in enumerate(prev)])
            back=mat.argmax(0); scores=mat[back,np.arange(len(cur))]-np.array([b[1]**2/(2*HMM_SIGMA**2) for b in cur])
            if not np.isfinite(scores).any(): return None
            backs.append(back)
        idx=int(scores.argmax()); indices=[idx]
        for back in reversed(backs):
            idx=int(back[idx]); indices.append(idx)
        ids=[row[i][0] for row,i in zip(candidates,reversed(indices))]
        # Observation-aligned HMM states; collapse dwell duplicates, do not secretly
        # insert intermediate roads (skipped links are relevant to paper IV-G).
        seq=[]; hours=[]; days=[]
        for i,p in zip(ids,gps):
            if seq and seq[-1]==i: continue
            time=datetime.fromisoformat(p["time"])
            seq.append(i); hours.append(time.hour); days.append(time.weekday())
        return {"id":record["id"],"segments":seq,"hour":hours,"day":days}

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=DATASETS,required=True); p.add_argument("--gps",type=Path); p.add_argument("--road",type=Path); p.add_argument("--out",type=Path);p.add_argument("--split-seed",type=int,default=SPLIT_SEED)
    a=p.parse_args(); base=DATA/a.dataset; out=a.out or base; road=read_json((a.road or base/"road")/"graph.json")
    matcher=Matcher(road); rows=[]; seen=0; matched=0
    for r in iter_jsonl(a.gps or base/"gps.jsonl"):
        seen+=1; m=matcher.match(r)
        if m: matched+=1
        if m and MIN_SEGMENTS<=len(m["segments"])<=MAX_SEGMENTS: rows.append(m)
    # Fixed-size sample from the eligible mapped pool, then 75:25 split.
    n=DATASETS[a.dataset]["n"]; total=math.ceil(n/TRAIN_RATIO)
    if len(rows)<total: raise ValueError(f"Eligible mapped trips {len(rows)} < required {total}; full protocol cannot proceed")
    if len({r["id"] for r in rows})!=len(rows): raise ValueError("Duplicate trajectory IDs")
    rng=np.random.default_rng(a.split_seed); order=rng.permutation(len(rows))[:total]
    write_jsonl(out/"train.jsonl",(rows[i] for i in order[:n]))
    write_jsonl(out/"test.jsonl",(rows[i] for i in order[n:]))
    write_json(out/"split.json",{"dataset":a.dataset,"graph_id":road["graph_id"],"split_seed":a.split_seed,"train":n,"test":total-n,
        "eligible":len(rows),"input_trips":seen,"matched":matched,"eligible_rate":len(rows)/seen,
        "train_sha256":sha256_file(out/"train.jsonl"),"test_sha256":sha256_file(out/"test.jsonl")})
if __name__=="__main__":main()
