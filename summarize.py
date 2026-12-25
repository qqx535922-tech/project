"""Three independent seeds: mean, sample SD, Student t CI; no fabricated values."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import t
from utils import read_json,write_json,write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument("metrics",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    runs=[read_json(p) for p in a.metrics]
    if len(runs)!=3:raise ValueError("Exactly three runs required")
    for k in ("dataset","variant","target_epsilon","graph_id"):
        if len({r["model"][k] for r in runs})!=1:raise ValueError(f"Inconsistent {k}")
    if len({r["model"]["seed"] for r in runs})!=3:raise ValueError("Seeds not independent")
    result={"model":{k:runs[0]["model"][k] for k in ("dataset","variant","target_epsilon","graph_id")},"runs":3}
    for key in ("HD_km","Segment_JSD","Length_JSD","MI","ITR_percent","MIA_AUC","generation_success"):
        if not all(r.get(key) is not None for r in runs):continue
        x=np.array([r[key] for r in runs]);mean=float(x.mean());sd=float(x.std(ddof=1));margin=float(t.ppf(.975,2)*sd/np.sqrt(3))
        result[key]={"mean":mean,"sample_sd":sd,"ci95":[mean-margin,mean+margin]}
    write_json(a.out,result)
    write_csv(a.out.with_suffix(".csv"),[{**result["model"],"metric":k,"mean":v["mean"],"sample_sd":v["sample_sd"],"ci95_low":v["ci95"][0],"ci95_high":v["ci95"][1]} for k,v in result.items() if k not in ("model","runs")])
if __name__=="__main__":main()
