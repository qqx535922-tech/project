"""Public directed OSM edge -> road-segment node graph; preserves parallel edges."""
import argparse, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import osmnx as ox
from shapely.geometry import LineString
from shapely.ops import transform
from pyproj import Transformer
from config import *
from utils import write_json, read_json, sha256_file

def build(dataset, graphml, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if not Path(graphml).exists():
        g=ox.graph_from_bbox(DATASETS[dataset]["bbox"],network_type=DATASETS[dataset]["network"],retain_all=True)
        Path(graphml).parent.mkdir(parents=True,exist_ok=True)
        ox.save_graphml(g,graphml)
    g=ox.load_graphml(graphml)
    gp=ox.project_graph(g)
    inverse=Transformer.from_crs(gp.graph["crs"],"EPSG:4326",always_xy=True)
    segs=[]; features=[]; outgoing=defaultdict(list)
    for i,(u,v,k,d) in enumerate(sorted(gp.edges(keys=True,data=True),key=lambda x:tuple(map(str,x[:3])))):
        start=(gp.nodes[u]["x"],gp.nodes[u]["y"]); end=(gp.nodes[v]["x"],gp.nodes[v]["y"])
        geom=d.get("geometry",LineString([start,end]))
        coords=list(geom.coords)
        if np.linalg.norm(np.asarray(coords[-1])-start)<np.linalg.norm(np.asarray(coords[0])-start):
            coords.reverse(); geom=LineString(coords)
        length=max(float(d.get("length",geom.length)),0.01)
        chord= max(float(np.linalg.norm(np.asarray(coords[-1])-coords[0])),0.01)
        raw=d.get("lanes",1)
        try: lanes=float(str(raw[0] if isinstance(raw,list) else raw).split(";")[0])
        except (ValueError,IndexError): lanes=1.
        lon,lat=inverse.transform(geom.centroid.x,geom.centroid.y)
        features.append([length,geom.length/chord,lanes,lon,lat])
        segs.append({"id":i,"u":str(u),"v":str(v),"key":str(k),"length":length,"xy":[list(p) for p in coords],"centroid":[lon,lat]})
        outgoing[str(u)].append(i)
    if not segs: raise ValueError("Empty public road graph")
    neighbors=[outgoing[s["v"]] for s in segs]
    x=np.asarray(features,dtype=np.float32)
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-6)
    np.save(out/"features.npy",x)
    write_json(out/"graph.json",{"crs":str(gp.graph["crs"]),"segments":segs,"neighbors":neighbors,
        "graph_id":hashlib.sha256(repr((str(gp.graph["crs"]),segs,neighbors)).encode()+x.tobytes()).hexdigest(), "osm_sha256":sha256_file(graphml), "dataset":dataset})
def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",choices=DATASETS,required=True); p.add_argument("--graphml",type=Path); p.add_argument("--out",type=Path)
    a=p.parse_args(); base=DATA/a.dataset
    build(a.dataset,a.graphml or base/"osm.graphml",a.out or base/"road")
if __name__=="__main__":main()
